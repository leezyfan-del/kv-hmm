"""Sample only GPU1 and CPU pressure during the four-process comparison."""
import json
from pathlib import Path
import time
import pynvml as nv


root=Path(__file__).resolve().parent
order=json.loads((root/'design.json').read_text())['order']
nv.nvmlInit()
try:
    handle=nv.nvmlDeviceGetHandleByIndex(1)
    uuid=nv.nvmlDeviceGetUUID(handle)
    if isinstance(uuid,bytes): uuid=uuid.decode()
    assert uuid=='GPU-17feba9c-90d4-ef38-f190-bb8f18af47ba'
    with (root/'gpu1-hardware.jsonl').open('x',buffering=1) as out:
        while True:
            status=root/'status.json'
            done=json.loads(status.read_text()) if status.exists() else {}
            if len(done)==len(order):break
            arm=next(k for k in order if k not in done)
            start=time.monotonic()
            measured=(root/arm/'requests.jsonl').exists() and not (root/arm/'summary.json').exists()
            util=nv.nvmlDeviceGetUtilizationRates(handle)
            out.write(json.dumps(dict(unix_s=time.time(),device_uuid=uuid,arm=arm,approx_measured=measured,
                sm_mhz=nv.nvmlDeviceGetClockInfo(handle,nv.NVML_CLOCK_SM),memory_mhz=nv.nvmlDeviceGetClockInfo(handle,nv.NVML_CLOCK_MEM),
                power_w=nv.nvmlDeviceGetPowerUsage(handle)/1000,temp_c=nv.nvmlDeviceGetTemperature(handle,nv.NVML_TEMPERATURE_GPU),
                gpu_percent=util.gpu,cpu_host_psi_some=Path('/proc/pressure/cpu').read_text().splitlines()[0]))+'\n')
            time.sleep(max(0,1-(time.monotonic()-start)))
finally:
    nv.nvmlShutdown()
