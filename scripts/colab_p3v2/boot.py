# Colab VM 부트스트랩: bundle.tgz를 풀고 run_pipeline.sh를 setsid로 분리 기동한 뒤 즉시 반환한다.
import os
import subprocess
import time

W = "/content/w"
os.makedirs(W, exist_ok=True)
subprocess.run(["tar", "xzf", "/content/bundle.tgz", "-C", W], check=True)
subprocess.run(["chmod", "+x", f"{W}/run_pipeline.sh"], check=True)
for fn in os.listdir(f"{W}/jobs"):
    if fn.endswith(".sh"):
        os.chmod(f"{W}/jobs/{fn}", 0o755)
log = open(f"{W}/master.log", "w")
p = subprocess.Popen(["bash", f"{W}/run_pipeline.sh"], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
open(f"{W}/MASTER_PID", "w").write(str(p.pid))
time.sleep(2)
print("BOOT_OK", "pid=", p.pid, "poll=", p.poll(), flush=True)
