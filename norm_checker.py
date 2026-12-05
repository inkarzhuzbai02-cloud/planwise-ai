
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
    rooms_count: int
    building_type: str = "apartment"
    apartment_class: str = None


class NormChecker:

    def __init__(self, rules_file="residential_layout_rules.json"):
        path = Path(__file__).parent / rules_file

        with open(path, "r", encoding="utf-8") as file:
            self.data = json.load(file)

        self.rules = {
            rule["id"]: rule
            for rule in self.data["rules"]
        }

    def check(self, layout):
        findings = []

        building_type = (
            layout.building_type or ""
        ).lower().strip()

        if building_type in [
            "individual_house",
            "private_house",
            "house"
        ]:
            findings.append(
                self.result(
                    self.rules["RES_MH_001"],
                    "not_applicable",
                    "Требование относится к квартирам, "
                    "а не к индивидуальным жилым домам."
                )
            )

            findings.append(
                self.result(
                    self.rules["RES_MH_004"],
                    "not_applicable",
                    "Требование относится к квартирам, "
                    "а не к индивидуальным жилым домам."
                )
            )

        elif building_type in ["apartment", "flat"]:
            findings.append(
                self.check_living_room(layout)
            )

            findings.append(
                self.check_kitchen(layout)
            )

        else:
            for rule_id in [
                "RES_MH_001",
                "RES_MH_004"
            ]:
                findings.append(
                    self.result(
                        self.rules[rule_id],
                        "insufficient_data",
                        "Не удалось определить тип здания."
                    )
                )

        findings.extend(
            self.check_lighting(layout)
        )

        return {
            "norm_code": self.data["norm_code"],
            "overall_status": self.get_overall_status(findings),
            "verification_notice": (
                "Результаты предварительные. Требуется сверка "
                "с актуальным полным текстом нормативного документа."
            ),
            "findings": findings
        }

    def check_living_room(self, layout):
        rule = self.rules["RES_MH_001"]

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
            if room.room_type.lower().strip() == "living_room"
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
        rule = self.rules["RES_MH_004"]

        kitchen_types = [
            "kitchen",
            "kitchen_living_room",
            "kitchen_living"
        ]

        kitchens = [
            room for room in layout.rooms
            if room.room_type.lower().strip() in kitchen_types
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

        minimum = rule["min_area_by_rooms_m2"][
            str(layout.rooms_count)
        ]

        if kitchen.is_attic:
            minimum = rule["attic_min_area_m2"]

        return self.result(
            rule,
            "pass" if kitchen.area_m2 >= minimum else "fail",
            f"Площадь кухни: {kitchen.area_m2} м². "
            f"Минимум: {minimum} м²."
        )

    def check_lighting(self, layout):
        rule = self.rules["RES_MH_008"]
        results = []

        room_types = rule["room_types"]

        checked_rooms = [
            room for room in layout.rooms
            if room.room_type in room_types
        ]

        if not checked_rooms:
            return [
                self.result(
                    rule,
                    "insufficient_data",
                    "Не обнаружены помещения для проверки естественного освещения."
                )
            ]

        for room in checked_rooms:

            if (
                room.area_m2 <= 0
                or room.window_area_m2 is None
                or room.windows_detected is not True
            ):
                results.append(
                    self.result(
                        rule,
                        "insufficient_data",
                        f"Недостаточно данных для проверки освещения: "
                        f"{room.name}. Нужна площадь окон."
                    )
                )
                continue

            ratio = room.window_area_m2 / room.area_m2

            if room.is_attic:
                passed = (
                    ratio >= rule["attic_minimum_ratio"]
                )
                requirement = "не менее 1:10"

            else:
                passed = (
                    rule["window_to_floor_ratio"]["minimum"]
                    <= ratio
                    <= rule["window_to_floor_ratio"]["maximum"]
                )
                requirement = "от 1:8 до 1:5,5"

            results.append(
                self.result(
                    rule,
                    "pass" if passed else "fail",
                    f"{room.name}: отношение площади окна "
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
            "paragraph": rule["paragraph"],
            "status": status,
            "message": message,
            "verified": rule.get("verified", False)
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
        apartment_class="III"
    )

    checker = NormChecker()
    result = checker.check(test_layout)

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        )
    )
