"""Deposit independently reproduced service-order evidence with explicit source checksums."""
import io
import json
import zipfile
from prepare_wave3 import HERE,digest,encode,put


def main():
    folder=HERE.parent/"diplom-rl90-order-identification/order-evidence";folder.mkdir(exist_ok=True)
    prefix="terminal-confirmation/necessary-order/"
    files=["service-order-bound-plan.json","survey/service-order-screen.json","service-order-screen.zip",
           "necessary-order-plan.json","survey/order-direction-teacher.json","order-direction-teacher.zip",
           prefix+"selection.json",prefix+"decision.json",prefix+"independent-replay.json","necessary-order-selection-trips.zip",
           "individual-order-plan.json","survey/individual-order.json","individual-order.zip","extra-map-separation-necessary-order.json"]
    put(folder/"receipts.json",encode({f:digest(HERE/f) for f in files}))
    records=io.BytesIO()
    with zipfile.ZipFile(records,"w") as z:
        for f in files:
            if f.endswith(".json"):
                info=zipfile.ZipInfo(f);info.compress_type=zipfile.ZIP_DEFLATED;z.writestr(info,(HERE/f).read_bytes())
    put(folder/"measurements.zip",records.getvalue())
    b=json.loads((HERE/files[1]).read_bytes());n=json.loads((HERE/"survey/individual-order.json").read_bytes())
    assert b["failure"]["sole_order_at_loss"]==45 and not n["proceed"]
    def exp(id_,text,method,repro):
        return dict(id=id_,kind="experiment",text=text,refs=[],files=["receipts.json","measurements.zip"],
                    details=dict(state="executed",method=method,reproduce=repro))
    items=[exp("necessary-order-proof","На 600 учебных картах существование только одного порядка на живой развилке установлено для 67 из 98 отказов. В последнем жизнеспособном выборе 42 раза требовалась F и три раза R. Все 9974 состояния успешных поездок сохранили фактическую последовательность обслуживаний.",
               "Нижние оценки по оптимистическому графу проверены относительно истинной геометрии для всех восьми поступков и реального последующего движения.","screen_service_orders.py"),
           exp("conditional-fuel-teacher","Замена ошибочного хода на фактически приближающий к F при доказанном обязательном порядке и запасе до одного дала 540/600 вместо 502/600, 38 спасений и ноль потерь. Для обеих станций при запасе до восьми получилось 541/600, 40 спасений и одна потеря.",
               "Действительная симуляция девяти условий учителя с передачей управления обычной W9 и проверкой исходов по траекториям.","order_direction_teacher.py"),
           exp("public-physical-order","Замороженная модель по обычному прогнозу прошла 88/85 при 89/85 у W9 на двух новых сотнях. Для 3394 живых развилок с одним доказанным именованным сервисом истинный спуск к нему совпал со спуском к ближайшему сервису его типа.",
               "Предварительный выбор по физическим поездкам, свежие геометрии, независимое воспроизведение. Анализ названного сервиса проверил 102688 действий по фактической геометрии.",
               "run_policy_series.py necessary-order, audit_selected_trips.py necessary-order, individual_order_screen.py"),
           dict(id="order-decision",kind="decision",text="Кандидат по обычным датчикам не прошёл условие перехода к новым четырём сотням. Положительная серия учителя мотивирует отдельное обучение направления именно при обязательной первой заправке.",
                refs=["public-physical-order","conditional-fuel-teacher"],files=[],details={})]
    put(folder/"submission.json",encode(dict(records=items,summary="Проверены физический порядок обслуживания, учитель, стационарный предсказатель и именованные станции.",
                                            next=["Обучить специализированное движение при одном допустимом порядке и проверить на новых геометриях."])))


if __name__=="__main__":main()
