# 짧은 커널 킵얼라이브(20초): 매 호출마다 colab-cli get_session()이 프록시 토큰을 자동 갱신하고 커널 활성을 유지한다.
import os
import time

W = "/content/w"
for _ in range(4):
    if os.path.exists(f"{W}/ALL_DONE") or os.path.exists(f"{W}/FAILED"):
        break
    time.sleep(5)
st = open(f"{W}/STATUS").read().strip() if os.path.exists(f"{W}/STATUS") else "booting"
state = "ALL_DONE" if os.path.exists(f"{W}/ALL_DONE") else ("FAILED" if os.path.exists(f"{W}/FAILED") else "RUNNING")
pid = open(f"{W}/MASTER_PID").read().strip() if os.path.exists(f"{W}/MASTER_PID") else "?"
alive = os.path.exists(f"/proc/{pid}") if pid.isdigit() else False
print(f"HB state={state} alive={alive} pid={pid} | {st}", flush=True)
