"""Подготовить отчёт, когда действующий диспетчер E-0095 зафиксирует итог серии."""
import msvcrt
import time
import traceback
from common import HERE, save
from close_report import finish, verify_completion

def main():
    with (HERE/"report.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        while not (HERE/"terminal.json").is_file():
            time.sleep(45)
        try:
            if (HERE/"completion-audit.json").exists():
                verify_completion()
            else:
                finish()
        except Exception:
            save(HERE/"report-error.json",dict(error=traceback.format_exc()))
            raise

if __name__=="__main__":
    main()
