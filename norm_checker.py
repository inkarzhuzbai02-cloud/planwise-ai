
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Room:
    name: str
    room_type: str
    area_m2: float
    window_area_m2: float = None
    windows_detected: bool = False
    is_attic: bool = False


@dataclass
class ApartmentLayout:
    rooms: list
    rooms_count: int = None
    building_type: str = "apartment"
    apartment_class: str = None


class NormChecker:

    def __init__(
        self,
        rules_file="residential_layout_rules.json"
    ):
        path = Path(__file__).parent / rules_file

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:
            self.data = json.load(file)

        self.rules = {
            rule["id"]: rule
            for rule in self.data.get("rules", [])
        }

    @staticmethod
    def normalize(value):
        return str(value or "").lower().strip()

    @staticmethod
    def normalize_building_type(value):

        value = str(
            value or ""
        ).lower().strip()

        if value in [
            "individual_house",
            "private_house",
            "house",
            "индивидуальный жилой дом",
            "индивидуальный жилой",
            "индивидуальный дом",
            "частный дом",
            "жилой дом",
            "частный жилой дом"
        ]:
            return "individual_house"

        if value in [
            "apartment",
            "flat",
            "квартира",
            "многоквартирный дом"
        ]:
            return "apartment"

        return "unknown"

    def check(self, layout):

        building_type = self.normalize_building_type(
            layout.building_type
        )

        # Индивидуальный жилой дом.
        # Квартирные нормы не применяются.
        if building_type == "individual_house":

            message = (
                "Для индивидуальных жилых домов у нас "
                "ещё не загружены нормативы."
            )

            return {
                "norm_code": None,
                "building_type": "individual_house",
                "overall_status": "not_checked",
                "verification_notice": message,
                "findings": [],
                "summary": {
                    "message": message
                }
            }

        # Неизвестный тип здания.
        if building_type != "apartment":

            message = (
                "Не удалось определить тип здания. "
                "Нормативная проверка не выполнена."
            )

            return {
                "norm_code": None,
                "building_type": "unknown",
                "overall_status": "not_checked",
                "verification_notice": message,
                "findings": [],
                "summary": {
                    "message": message
                }
            }

        # Нормативная проверка квартиры.
        findings = [
            self.check_living_room(layout),
            self.check_kitchen(layout)
        ]

        findings.extend(
            self.check_lighting(layout)
        )

        return {
            "norm_code": self.data.get("norm_code"),
            "building_type": "apartment",
            "overall_status": self.get_overall_status(
                findings
            ),
            "verification_notice": (
                "Результаты предварительные. Требуется сверка "
                "с актуальным полным текстом нормативного документа."
            ),
            "findings": findings,
            "summary": self.make_summary(findings)
        }

    def check_living_room(self, layout):

        rule = self.rules.get("RES_MH_001")

        if not rule:
            return self.missing_rule("RES_MH_001")

        if not layout.rooms_count or layout.rooms_count <= 0:
            return self.result(
                rule,
                "insufficient_data",
                "Не удалось определить количество комнат."
            )

        if layout.rooms_count != 1:
            return self.result(
                rule,
                "not_applicable",
                "Требование относится к однокомнатным квартирам."
            )

        if layout.apartment_class not in ["III", "IV"]:
            return self.result(
                rule,
                "insufficient_data",
                "Не указан класс квартиры III или IV."
            )

        rooms = [
            room for room in layout.rooms
            if self.normalize(room.room_type) == "living_room"
        ]

        if not rooms:
            return self.result(
                rule,
                "insufficient_data",
                "Гостиная не обнаружена."
            )

        area = rooms[0].area_m2
        minimum = rule["min_area_m2"]

        return self.result(
            rule,
            "pass" if area >= minimum else "fail",
            f"Площадь гостиной: {area} м². "
            f"Минимум: {minimum} м²."
        )

    def check_kitchen(self, layout):

        rule = self.rules.get("RES_MH_004")

        if not rule:
            return self.missing_rule("RES_MH_004")

        kitchen_types = [
            "kitchen",
            "kitchen_living_room",
            "kitchen_living"
        ]

        kitchens = [
            room for room in layout.rooms
            if self.normalize(room.room_type) in kitchen_types
        ]

        if not kitchens:
            return self.result(
                rule,
                "insufficient_data",
                "Кухня или кухня-гостиная не обнаружена."
            )

        if layout.rooms_count not in [1, 2, 3, 4]:
            return self.result(
                rule,
                "insufficient_data",
                "Нет требования для указанного количества комнат."
            )

        kitchen = kitchens[0]

        minimum = rule["min_area_by_rooms_m2"].get(
            str(layout.rooms_count)
        )

        if minimum is None:
            return self.result(
                rule,
                "insufficient_data",
                "Не указана минимальная площадь для этого "
                "количества комнат."
            )

        if kitchen.is_attic:
            minimum = rule.get(
                "attic_min_area_m2",
                minimum
            )

        return self.result(
            rule,
            "pass" if kitchen.area_m2 >= minimum else "fail",
            f"Площадь кухни: {kitchen.area_m2} м². "
            f"Минимум: {minimum} м²."
        )

    def check_lighting(self, layout):

        rule = self.rules.get("RES_MH_008")

        if not rule:
            return [
                self.missing_rule("RES_MH_008")
            ]

        results = []

        room_types = [
            self.normalize(item)
            for item in rule.get("room_types", [])
        ]

        if "living_room" in room_types:
            room_types.extend([
                "kitchen_living_room",
                "kitchen_living"
            ])

        checked_rooms = [
            room for room in layout.rooms
            if self.normalize(room.room_type) in room_types
        ]

        if not checked_rooms:
            return [
                self.result(
                    rule,
                    "insufficient_data",
                    "Не обнаружены помещения для проверки "
                    "естественного освещения."
                )
            ]

        for room in checked_rooms:

            if (
                room.area_m2 is None
                or room.area_m2 <= 0
                or room.window_area_m2 is None
                or room.windows_detected is not True
            ):
                results.append(
                    self.result(
                        rule,
                        "insufficient_data",
                        f"{room.name}: недостаточно данных. "
                        "Для проверки нужна площадь окон."
                    )
                )
                continue

            ratio = (
                room.window_area_m2 / room.area_m2
            )

            if room.is_attic:

                passed = (
                    ratio >= rule["attic_minimum_ratio"]
                )

                requirement = "не менее 1:10"

            else:

                minimum = rule[
                    "window_to_floor_ratio"
                ]["minimum"]

                maximum = rule[
                    "window_to_floor_ratio"
                ]["maximum"]

                passed = minimum <= ratio <= maximum

                requirement = "от 1:8 до 1:5,5"

            results.append(
                self.result(
                    rule,
                    "pass" if passed else "fail",
                    f"{room.name}: отношение площади окон "
                    f"к площади пола {ratio:.3f}. "
                    f"Требование: {requirement}."
                )
            )

        return results

    @staticmethod
    def result(rule, status, message):

        return {
            "rule_id": rule["id"],
            "name": rule["name"],
            "paragraph": rule.get("paragraph"),
            "status": status,
            "message": message,
            "verified": rule.get("verified", False)
        }

    @staticmethod
    def missing_rule(rule_id):

        return {
            "rule_id": rule_id,
            "name": "Нормативное требование",
            "paragraph": None,
            "status": "insufficient_data",
            "message": "Правило отсутствует в нормативной базе.",
            "verified": False
        }

    @staticmethod
    def make_summary(findings):

        counts = {
            "pass": 0,
            "fail": 0,
            "insufficient_data": 0,
            "not_applicable": 0
        }

        for item in findings:

            status = item["status"]

            if status in counts:
                counts[status] += 1

        return {
            "passed": counts["pass"],
            "failed": counts["fail"],
            "insufficient_data": counts["insufficient_data"],
            "not_applicable": counts["not_applicable"],
            "total": len(findings)
        }

    @staticmethod
    def get_overall_status(findings):

        statuses = [
            item["status"]
            for item in findings
        ]

        if "fail" in statuses:
            return "non_compliant"

        if "insufficient_data" in statuses:
            return "partially_checked"

        if "pass" in statuses:
            return "compliant_with_warnings"

        return "not_checked"


if __name__ == "__main__":

    test_layout = ApartmentLayout(
        rooms=[
            Room("Гостиная", "living_room", 18),
            Room("Кухня", "kitchen", 10),
            Room("Спальня", "bedroom", 14, 2, True)
        ],
        rooms_count=1,
        building_type="apartment",
        apartment_class="III"
    )

    checker = NormChecker()

    result = checker.check(
        test_layout
    )

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        )
    )
