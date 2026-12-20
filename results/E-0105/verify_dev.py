"""Recompute both frozen policies' argmax on the recorded development observations."""
import sys
from cuda_profile import HERE, PAIRED, prepare, profile


def main():
    torch = prepare()
    sys.path.insert(0,str(PAIRED))
    from verify_actions import replay
    from paired_curriculum import course
    from common import digest, read

    checked = read(HERE/"verified.json")
    assert digest(HERE/"registration.json") == checked["registration"]
    assert profile(torch) == read(HERE/"registration.json")["device"]
    dev = course.assess_rows("dev")
    answers = []
    for label in ("A","B"):
        folder = HERE/label/"scratch"
        weights = folder/"b12/weights.pt"
        assert digest(weights) == checked["blocks"][-1]["weights"]
        assert digest(folder/"dev/rides.json") == checked["dev"]["tape"]
        answer = replay(folder/"dev",dev,weights)
        assert answer["actions"] == checked["dev"]["actions"] and answer["mismatches"]==0
        print(label,answer["actions"],"actions,",answer["mismatches"],"different,",len(answer["loops"]),"loops")
        answers.append(answer)
    assert answers[0]==answers[1]


if __name__=="__main__":
    main()
