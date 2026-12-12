"""Linux execution boundary for the two evaluation-only, untrusted submissions."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

LIMIT = 12 * 1024 * 1024
BRIDGE = Path(__file__).with_name("team_native.py")
MODELS = {"team_inseong_l1": "inseong", "team_eunpyo_lgbm_e5": "eunpyo"}
APPROVED_BUNDLES = {
    "team_inseong_l1":"44ed770d1c187df2fc4af1f78904983736b98884c88705181269faf22590f880",
    "team_eunpyo_lgbm_e5":"7c504091161868cb0d936e8b693a54c735287e400560dd279ccd3f721df0b48d",
}


def bind_lifetime(owner_pid):
    import signal
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(1,signal.SIGKILL,0,0,0)!=0 or os.getppid()!=owner_pid:
        raise RuntimeError("team supervisor no longer owns worker")


def local_sockets_only():
    import errno
    import socket
    lib=ctypes.CDLL("libseccomp.so.2")
    class Comparison(ctypes.Structure):
        _fields_=[("arg",ctypes.c_uint),("op",ctypes.c_int),("a",ctypes.c_uint64),("b",ctypes.c_uint64)]
    lib.seccomp_init.argtypes=[ctypes.c_uint32]
    lib.seccomp_init.restype=ctypes.c_void_p
    lib.seccomp_rule_add_array.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint,ctypes.POINTER(Comparison)]
    lib.seccomp_load.argtypes=[ctypes.c_void_p]
    lib.seccomp_release.argtypes=[ctypes.c_void_p]
    ctx=lib.seccomp_init(0x7fff0000)
    if not ctx:raise RuntimeError("seccomp init")
    try:
        for name in ("socket","socketpair","io_uring_setup","keyctl","request_key","add_key","ptrace"):
            number=lib.seccomp_syscall_resolve_name(name.encode())
            if number<0:raise RuntimeError("seccomp syscall unavailable")
            cmp=Comparison(0,1,socket.AF_UNIX,0) if name in ("socket","socketpair") else None
            if lib.seccomp_rule_add_array(ctx,0x50000|errno.EPERM,number,int(cmp is not None),ctypes.byref(cmp) if cmp is not None else None):
                raise RuntimeError("seccomp rule")
        if lib.seccomp_load(ctx)!=0:raise RuntimeError("seccomp load")
    finally:lib.seccomp_release(ctx)
    for family in (socket.AF_INET,socket.AF_INET6,getattr(socket,"AF_VSOCK",40)):
        try:
            with socket.socket(family,socket.SOCK_STREAM):pass
        except OSError as exc:
            if exc.errno==errno.EPERM:continue
        raise RuntimeError("non-local sockets must fail closed")


def file_sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def check_bundle(base, engine_id, signature):
    base = Path(base).resolve(strict=True)
    identity = base / "identity.json"
    if signature != APPROVED_BUNDLES[engine_id] or file_sha(identity) != signature:
        raise ValueError("team runtime identity mismatch")
    info = json.loads(identity.read_bytes())
    if info["model"] != MODELS[engine_id]:
        raise ValueError("team runtime model mismatch")
    model, vendor = base / "model", base / info["vendor"]
    if model.resolve().parent != base or vendor.resolve().parent != base:
        raise ValueError("bundle path outside preparation")
    for folder, expected in ((model, info["files"]), (vendor, info["vendor_files"])):
        actual = set()
        for path in folder.rglob("*"):
            if path.is_symlink():
                raise ValueError("symlink in private bundle")
            if path.is_file():
                name = path.relative_to(folder).as_posix()
                if name not in expected or file_sha(path) != expected[name]:
                    raise ValueError("unsealed runtime file")
                actual.add(name)
        if actual != set(expected):
            raise ValueError("incomplete runtime")
    return model, vendor


class Jail:
    """No host-side import, pickle or child-supplied command. One PID namespace per session."""
    def __init__(self, model, vendor, engine_id, purpose="adapter"):
        if sys.platform != "linux" or engine_id not in MODELS or purpose not in {"adapter","oracle","probe","decision","fallback","trace-oracle","trace-adapter"}:
            raise RuntimeError("verified Linux namespace runtime required")
        self.proc = None
        try:
            supervisor=str(Path(__file__).resolve())
            cmd = [sys.executable,"-I","-B",supervisor,"owned",str(os.getpid()),
                   "/usr/bin/unshare", "--user", "--map-root-user", "--mount", "--net", "--ipc", "--uts",
                   "--pid", "--fork", "--kill-child=KILL", sys.executable, "-I", "-B",
                   supervisor, "enter", "/var/tmp", str(model), str(vendor),
                   str(BRIDGE.resolve()), engine_id, purpose]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=None if purpose=="probe" else subprocess.DEVNULL, close_fds=True, cwd="/",
                                         env={"PATH":"/usr/bin:/bin","LANG":"C.UTF-8"})
            self.attestation = self.receive()
            if self.attestation.get("protected") is not True:
                raise RuntimeError("OS isolation attestation failed")
        except BaseException:
            self.close()
            raise

    def receive(self):
        line = self.proc.stdout.readline(LIMIT+1)
        if not line.endswith(b"\n") or len(line)>LIMIT:
            raise RuntimeError("isolated worker stopped or exceeded JSON limit")
        data = json.loads(line)
        if not isinstance(data, dict):
            raise RuntimeError("invalid worker message")
        if "failure" in data:
            kind=data["failure"]
            known={"ValueError","RuntimeError","FileNotFoundError","ModuleNotFoundError","MemoryError","ImportError"}
            raise RuntimeError("isolated worker failure: "+(kind if isinstance(kind,str) and kind in known else "native_error"))
        return data

    def ask(self, data):
        line = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()+b"\n"
        if len(line)>LIMIT:
            raise ValueError("isolated request too large")
        self.proc.stdin.write(line)
        self.proc.stdin.flush()
        return self.receive()

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3)
            self.proc.stdout.close()


def enter(root, model, vendor, bridge, engine_id, purpose):
    """This trusted initializer owns the mount table. Submitter imports follow exec only."""
    import resource
    root = Path(root)
    if root!=Path("/var/tmp") or root.is_symlink():
        raise ValueError("private tmpfs mountpoint")
    def mount(*args):
        subprocess.run(["/usr/bin/mount",*map(str,args)],cwd="/",check=True)
    def readonly(source, dest):
        target = root / dest
        if Path(source).is_dir():
            target.mkdir(parents=True,exist_ok=True)
        else:
            target.parent.mkdir(parents=True,exist_ok=True)
            target.touch()
        mount("--bind",source,target)
        mount("-o","remount,bind,ro,nosuid,nodev",target)

    mount("--make-rprivate","/")
    mount("-t","tmpfs","-o","size=16m,nosuid,nodev","tmpfs",root)
    py = Path("/usr/bin/python3.12")
    readonly(py,"usr/bin/python3.12")
    for name in ("x86_64-linux-gnu","python3.12","locale"):
        readonly("/usr/lib/"+name,"usr/lib/"+name)
    for dest, target in (("lib","usr/lib"),("lib64","usr/lib/x86_64-linux-gnu"),("bin","usr/bin"),("tmp","work")):
        (root/dest).symlink_to(target)
    readonly(model,"model")
    readonly(vendor,"vendor")
    readonly(bridge,"bridge.py")
    if purpose.startswith("trace-"):
        readonly(Path(bridge).with_name("team_observe.py"),"observer/sitecustomize.py")
    for p in ("work","proc","dev/shm"):
        (root/p).mkdir(parents=True,exist_ok=True)
    mount("-t","tmpfs","-o","size=256m,mode=1777,nodev,nosuid,noexec","tmpfs",root/"work")
    mount("-t","tmpfs","-o","size=16m,mode=1777,nodev,nosuid,noexec","tmpfs",root/"dev/shm")
    for n in ("null","zero","urandom","random"):
        f=root/"dev"/n; f.touch()
        mount("--bind","/dev/"+n,f)
    mount("-t","proc","-o","ro,nosuid,nodev,noexec,hidepid=2","proc",root/"proc")
    mount("-o","remount,bind,ro,nosuid,nodev",root)
    os.chroot(root)
    os.chdir("/work")
    libc=ctypes.CDLL(None,use_errno=True)
    def prctl(cmd,*args):
        if libc.prctl(cmd,*args,0,0,0)<0:
            raise OSError(ctypes.get_errno(),"isolation prctl")
    prctl(38,1)  # PR_SET_NO_NEW_PRIVS
    prctl(28,3)  # SECBIT_NOROOT | SECBIT_NOROOT_LOCKED
    for cap in range(64):
        if libc.prctl(24,cap,0,0,0)<0 and ctypes.get_errno()!=22:
            raise RuntimeError("could not drop capability")
    header = (ctypes.c_uint32*2)(0x20080522,0)
    caps = (ctypes.c_uint32*6)()
    if libc.capset(ctypes.byref(header),ctypes.byref(caps))!=0:
        raise OSError(ctypes.get_errno(),"clear capabilities")
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_FSIZE,(128*1024**2,128*1024**2))
    resource.setrlimit(resource.RLIMIT_NOFILE,(128,128))
    resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
    resource.setrlimit(resource.RLIMIT_NPROC,(256,256))
    for fd in range(3,128):
        try: os.close(fd)
        except OSError: pass
    # These facts are obtained BEFORE any submitted Python or extension is imported.
    import socket
    status=dict(line.split(":\t",1) for line in Path("/proc/self/status").read_text().splitlines() if ":\t" in line)
    interfaces=socket.if_nameindex()
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
        route_error=sock.connect_ex(("192.0.2.1",9))  # UDP route lookup only, no payload
    hidden={path:not Path(path).exists() for path in ("/mnt","/home","/root","/run/WSL","/init","/workspace","/sys","/host-canary")}
    required = (os.getpid()==1 and status["NoNewPrivs"]=="1" and
                all(int(status[k],16)==0 for k in ("CapEff","CapPrm","CapBnd","CapAmb")) and
                {n for _,n in interfaces}=={"lo"} and route_error==101 and all(hidden.values()))
    if not required:
        raise RuntimeError("failed namespace or token check")
    local_sockets_only()
    evidence={"protected":True,"pid":os.getpid(),"capabilities":"zero","no_new_privs":True,
              "seccomp_socket_families":"AF_UNIX only; IPv4, IPv6 and VSOCK denied by kernel",
              "interfaces":[n for _,n in interfaces],"route_errno":route_error,"hidden":hidden,
              "root_read_only":bool(os.statvfs("/").f_flag & os.ST_RDONLY),
              "model_read_only":bool(os.statvfs("/model").f_flag & os.ST_RDONLY),
              "libraries_read_only":bool(os.statvfs("/vendor").f_flag & os.ST_RDONLY)}
    if not all(evidence[k] for k in ("root_read_only","model_read_only","libraries_read_only")):
        raise RuntimeError("writable execution assets")
    print(json.dumps(evidence),flush=True)
    env={"PATH":"/usr/bin","HOME":"/work","TMPDIR":"/work","LANG":"C.UTF-8","PYTHONPATH":"/vendor",
         "PYTHONDONTWRITEBYTECODE":"1","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1",
         "TOKENIZERS_PARALLELISM":"false","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1",
         "DATA_DIR":"/work/db","MODELS_DIR":"/model/backend/models","JUDGE_MODE":"model",
         "JUDGE_LOCAL_ONLY":"1","LINKTOMAP_V3_VARIANT":"L1"}
    if purpose.startswith("trace-"):
        env["PYTHONPATH"]="/observer:/vendor"
    os.execve(str(py),[str(py),"-B","/bridge.py",engine_id,purpose],env)


if __name__=="__main__":
    if len(sys.argv)==8 and sys.argv[1]=="enter":
        enter(*sys.argv[2:])
    elif len(sys.argv)>4 and sys.argv[1]=="owned" and sys.argv[3]=="/usr/bin/unshare":
        bind_lifetime(int(sys.argv[2]))
        os.execv("/usr/bin/unshare",sys.argv[3:])

