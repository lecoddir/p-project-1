# 특징 계산에 쓰는 상수 (generate.py에서 발췌)
import re
REF = r"그거|그것|이거|이것|그게|이게|방금|위에|이 부분|그 부분|거기"
BACK = r"아까|처음에|전에|앞서|예전|다시 (?:물|얘기|말)|이전에|지난번"
CMP = r"비교|차이|vs|VS|둘|두 |각각|공통|종합|정리"
STOP = set("그리고 그런데 하지만 그러면 어떻게 무엇 알려 설명 해줘 해주세요 있는 있어 하는 되는 대한 관련 이게 그거".split())
TOK = re.compile(r'[가-힣A-Za-z0-9]{2,}')
def toks(s): return {w for w in TOK.findall(s) if w not in STOP}
