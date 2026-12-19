"""Require a sustained low-load window before starting a timing experiment."""
import argparse
from pathlib import Path
import subprocess
import time


def counters():
    ticks = list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    return sum(ticks),ticks[3]+ticks[4]


def gpu():
    usage = subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu',
                                    '--format=csv,noheader,nounits'],text=True,timeout=10)
    return max(map(int,usage.splitlines()))


def wait(seconds, timeout):
    start = since = time.monotonic()
    total,idle = counters()
    while time.monotonic()-start < timeout:
        time.sleep(3)
        new,free = counters()
        cpu = 100*(1-(free-idle)/(new-total))
        total,idle = new,free
        graphics = gpu()
        now = time.monotonic()
        if cpu>15 or graphics>20:
            since = now
        print(f'{time.strftime("%T")} CPU {cpu:.1f}% GPU {graphics}% quiet {now-since:.1f}s',flush=True)
        if now-since >= seconds:
            return
    raise TimeoutError('No quiet window, benchmark did not start')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=int,default=60)
    parser.add_argument('--timeout',type=int,default=1800)
    args = parser.parse_args()
    wait(args.seconds,args.timeout)
