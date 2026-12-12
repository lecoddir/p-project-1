"""The release has its own route table and lifespan; it never mounts the research ASGI app."""
import asyncio
from contextlib import asynccontextmanager
import os
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import policy, storage


class StrictInput(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class NewSession(StrictInput):
    title: str | None = Field(None, max_length=100)
    engine_id: Literal["gasp_v1"] = "gasp_v1"


class ImportQuote(StrictInput):
    source: int = Field(alias="from", gt=0)
    text: str = Field(min_length=1, max_length=4000)


class ImportTurn(StrictInput):
    q: str = Field(min_length=1, max_length=8000)
    a: str = Field(min_length=1)
    title: str | None = None
    summary: str | None = None
    quote: ImportQuote | None = None


class ImportData(NewSession):
    turns: list[ImportTurn] = Field(min_length=1)


class AskQuote(StrictInput):
    node_id: int
    text: str = Field(min_length=1, max_length=4000)
    start: int | None = None
    end: int | None = None


class Ask(StrictInput):
    question: str = Field(default="", max_length=8000)
    quote: AskQuote | None = None


def create_app(*, fake=False, data_directory=None, proxy_origin=None):
    from .policy import ENGINE, LABEL
    import sys
    if sys.platform == "linux" and not fake:
        policy.require(proxy_origin is not None and os.environ.get("LTM_VOLUME"), "linux_managed_proxy_required")
    policy.safe_environment(fake)
    path = storage.data_path(data_directory or policy.ROOT.parents[1]/"service_data"/"8b3"/("synthetic" if fake else "service"))
    if os.environ.get("LTM_VOLUME"):
        from .volume import validate_mode
        validate_mode(fake)
        policy.require((path / ".release-id").is_file() and (path / "app.db").is_file(), "provisioned_store_required")
    if os.environ.get("DATA_DIR"):
        policy.require(storage.data_path(os.environ["DATA_DIR"]) == path, "data_directory_mismatch")
    os.environ["DATA_DIR"] = str(path)
    pins = policy.verify_bytes()
    from app import config, db, main as handlers, service_graph
    policy.require(config.DB_PATH == path/"app.db" and config.ANSWER_MOCK == fake and
                   config.SERVICE_RELATION_TRANSPORT == ("fake" if fake else "openai"), "loaded_config_mismatch")
    policy.require(1 <= config.MAX_UPLOAD_MB <= 64,"invalid_upload_limit")
    policy.verify_profile(pins)
    if not fake:
        from app.providers.openai_client import Settings
        Settings.from_env()
    from . import accounts, budget, operations, ownership, transport
    transport.install()
    operations.install_analysis()
    service_graph.CONTROLLER = "release_service.workers:controller"

    @asynccontextmanager
    async def lifespan(app):
        from app.graph_engines.registry import create_engine
        engine = create_engine(ENGINE)
        policy.require(engine.without is None and engine.engine_id == ENGINE, "readiness_engine_mismatch")
        del engine
        path.parent.mkdir(parents=True, exist_ok=True)
        from .instance import exclusive
        with exclusive(path):
            storage.initialize(path, fake)
            yield
            if handlers._background:
                await asyncio.gather(*list(handlers._background), return_exceptions=True)

    app = FastAPI(title="LinkToMap", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    accounts.install(app, fake and proxy_origin is None)
    from fastapi.exceptions import RequestValidationError
    @app.exception_handler(policy.PolicyError)
    async def incompatible(request,exc):
        return JSONResponse({"detail":"출시판의 엔진 또는 저장 상태를 확인해 주세요."},status_code=409,
                            headers={"Cache-Control":"no-store"})
    @app.exception_handler(RequestValidationError)
    async def invalid(request,exc):
        return JSONResponse({"detail":"입력 형식과 길이를 확인해 주세요."},status_code=422,
                            headers={"Cache-Control":"no-store"})
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[proxy_origin.hostname] if proxy_origin else ["localhost", "127.0.0.1", "[::1]"])

    @app.middleware("http")
    async def local_origin(request, call_next):
        if request.client is None or (proxy_origin is None and request.client.host not in ("127.0.0.1", "::1")):
            return JSONResponse({"detail":"로컬 접속 전용입니다."}, status_code=403)
        api=request.url.path.startswith("/api/")
        if api and (proxy_origin or not fake) and request.url.scheme!="https":
            return JSONResponse({"detail":"HTTPS 연결이 필요합니다."},status_code=403)
        origin=request.headers.get("origin")
        modifying=request.method not in ("GET","HEAD","OPTIONS")
        expected=str(request.base_url).rstrip("/")
        if (origin and origin!=expected) or (modifying and origin!=expected):
            return JSONResponse({"detail":"동일 출처에서 접속해 주세요."},status_code=403)
        if api and modifying:
            try:
                size=int(request.headers.get("content-length","0"))
            except ValueError:
                size=-1
            max_bytes=config.MAX_UPLOAD_MB*1024*1024+65536 if request.url.path.endswith("/files") else 2*1024*1024
            if not 0<=size<=max_bytes or "transfer-encoding" in request.headers:
                return JSONResponse({"detail":"요청 크기를 확인해 주세요."},status_code=413)
        if api and not request.url.path.startswith("/api/auth/"):
            try:
                user,raw=accounts.principal(request)
                if (modifying or request.headers.get("x-csrf-token")) and not accounts.same(request.headers.get("x-csrf-token"),accounts.proof(raw)):
                    return JSONResponse({"detail":"계정 정보를 확인해 주세요."},status_code=403,headers={"Cache-Control":"no-store","X-Account-Stale":"1"})
                import re
                at=re.fullmatch(r"/api/sessions/(\d+)/files",request.url.path)
                if modifying and at:
                    with db.connect() as c: ownership.belongs(c,user["id"],"sessions",int(at[1]))
                ownership.identity.set((user["id"],accounts.digest(raw)))
            except HTTPException as exc:
                return JSONResponse({"detail":exc.detail},status_code=exc.status_code,headers={"Cache-Control":"no-store"})
        response=await call_next(request)
        if api: response.headers["Cache-Control"]="no-store"
        response.headers["X-Content-Type-Options"]="nosniff"
        return response

    async def scope_guard(request: Request):
        if request.query_params:
            raise HTTPException(422, "지원하지 않는 요청 옵션입니다.")
        # A mutation of a title, position or link must never silently accept model/state overrides.
        if request.url.path not in ("/api/sessions", "/api/import"):
            selectors = {"user_id","owner_id","engine","engine_id","engine_version","version","without","ablation","checkpoint",
                         "source_ledger","graph_expansion","adaptive_verification","model","transport"}
            def has_override(value):
                if isinstance(value, dict):
                    return any(key.casefold() in selectors or has_override(v) for key,v in value.items())
                if isinstance(value, list):
                    return any(has_override(v) for v in value)
                return False
            content_type = request.headers.get("content-type","").lower()
            if "application/json" in content_type and await request.body():
                try:
                    overrides = has_override(await request.json())
                except (ValueError, UnicodeError, RecursionError):
                    raise HTTPException(422, "잘못된 JSON 본문입니다.") from None
                if overrides:
                    raise HTTPException(422, "출시 모델 설정은 변경할 수 없습니다.")
            if "multipart/form-data" in content_type and set(await request.form()) - {"file","node_id"}:
                raise HTTPException(422, "지원하지 않는 첨부 옵션입니다.")
        if request.url.path.endswith("/reanalyze") and await request.body():
            raise HTTPException(422, "재분석은 모델 설정을 받지 않습니다.")

    guards = [Depends(scope_guard)]

    @app.get("/api/status")
    def status():
        return {"engine":{"id":ENGINE,"version":policy.VERSION,"label":LABEL,"without":None},
                "answer":{"model":policy.MODEL,"mock":fake},
                "judge":{"ready":True,"loading":False,"error":None}}

    @app.post("/api/sessions", dependencies=guards)
    def new_session(body: NewSession = NewSession()):
        with budget.transaction() as c:
            uid=ownership.owner(c)
            sid=ownership.create(c,uid,(body.title or "").strip() or "새 대화")
            return dict(c.execute("SELECT * FROM sessions WHERE id=? AND user_id=?",(sid,uid)).fetchone())

    @app.post("/api/sessions/{sid}/ask", dependencies=guards)
    async def ask(sid: int, body: Ask):
        return await operations.ask(sid,body,fake)

    @app.post("/api/import", dependencies=guards)
    async def import_dialog(body: ImportData):
        return await asyncio.to_thread(operations.import_turns,body,fake)

    async def reanalyze(nid:int):
        return await operations.reanalyze(nid,fake)

    # Explicit reuse of audited handlers; no research status, import, sample, export or wildcard API.
    routes = [
        ("GET","/api/sessions",handlers.list_sessions),
        ("GET","/api/sessions/{sid}",handlers.get_session),
        ("PATCH","/api/sessions/{sid}",handlers.rename_session),
        ("DELETE","/api/sessions/{sid}",handlers.delete_session),
        ("POST","/api/sessions/{sid}/positions",handlers.save_positions),
        ("PATCH","/api/nodes/{nid}",handlers.patch_node),
        ("POST","/api/nodes/{nid}/reanalyze",handlers.reanalyze),
        ("GET","/api/sessions/{sid}/pending",handlers.pending_nodes),
        ("PUT","/api/sessions/{sid}/nodes/{nid}/parents",handlers.confirm_parents),
        ("POST","/api/sessions/{sid}/edges",handlers.create_ref_edge),
        ("PATCH","/api/edges/{eid}",handlers.patch_edge),
        ("DELETE","/api/edges/{eid}",handlers.delete_edge),
        ("POST","/api/sessions/{sid}/files",handlers.upload_file),
        ("GET","/api/files/{fid}",handlers.download_file),
        ("DELETE","/api/files/{fid}",handlers.remove_file),
        ("POST","/api/files/{fid}/links",handlers.add_file_link),
        ("DELETE","/api/files/{fid}/links/{nid}",handlers.remove_file_link),
    ]
    for method, url, handler in routes:
        if handler is handlers.list_sessions:
            endpoint=ownership.sessions
        elif handler is handlers.reanalyze:
            endpoint=reanalyze
        elif handler is handlers.delete_session:
            endpoint=ownership.delete
        elif handler is handlers.remove_file:
            endpoint=ownership.remove
        elif handler is handlers.download_file:
            endpoint=ownership.download
        elif handler is handlers.upload_file:
            endpoint=ownership.upload
        else:
            endpoint=ownership.scoped(handler)
        app.add_api_route(url, endpoint, methods=[method], dependencies=guards)
    if config.FRONTEND_DIST.is_dir():
        app.mount("/", StaticFiles(directory=config.FRONTEND_DIST, html=True), name="ui")
    return app
