"""One CPU validation pass per closed immutable arm, in order of completion."""
from verify109 import *
if __name__=="__main__":
    e=runtime(setup())
    todo={t+"-"+arm for t in ("H33","H29","S37","S38",*selected) for arm in (("old","new") if t in selected else ARMS)}
    while todo:
        for label in sorted(tuple(todo)):
            if (BR/label/"closed.json").is_file():
                verify(e,label)
                todo.remove(label)
        if todo:time.sleep(20)
