"""Общий словарь классов. Старые ID остаются прежними при расширении модели."""

BASE_CLASSES = {1: "apple", 2: "banana", 3: "pear", 4: "orange"}
SEVEN_CLASSES = {**BASE_CLASSES, 5: "lemon", 6: "mandarin", 7: "persimmon"}

# В экспортированном YOLO-наборе есть ложные метки Tomato/Strawberry.
# При подготовке берём официальные LVIS-аннотации, где этих подмен нет.
# Клементин относится к мандаринам.
LVIS_NAMES = [
    "almond", "apple", "apricot", "artichoke", "asparagus", "avocado", "banana",
    "tofu", "bell_pepper", "blackberry", "blueberry", "broccoli", "brussels_sprout",
    "cantaloupe", "carrot", "cauliflower", "cayenne_pepper", "celery", "cherry",
    "chickpea", "chili_pepper", "mandarin", "coconut", "corn", "cucumber", "date",
    "eggplant", "fig", "garlic", "ginger", "strawberry", "gourd", "grape",
    "green_bean", "green_onion", "tomato", "kiwi", "lemon", "lettuce", "lime",
    "mandarin", "melon", "mushroom", "onion", "orange", "papaya", "pea", "peach",
    "pear", "persimmon", "pickle", "pineapple", "potato", "prune", "pumpkin",
    "radish", "raspberry", "strawberry", "sweet_potato", "tomato", "turnip",
    "watermelon", "zucchini",
]
PRODUCE_CLASSES = dict(SEVEN_CLASSES)
for name in LVIS_NAMES:
    if name not in PRODUCE_CLASSES.values():
        PRODUCE_CLASSES[len(PRODUCE_CLASSES) + 1] = name
LVIS_TO_APP = {i: next(cid for cid, name in PRODUCE_CLASSES.items() if name == label)
               for i, label in enumerate(LVIS_NAMES)}

RUSSIAN = [
    "Яблоко", "Банан", "Груша", "Апельсин", "Лимон", "Мандарин", "Хурма",
    "Миндаль", "Абрикос", "Артишок", "Спаржа", "Авокадо", "Тофу",
    "Сладкий перец", "Ежевика", "Черника", "Брокколи", "Брюссельская капуста",
    "Канталупа", "Морковь", "Цветная капуста", "Кайенский перец", "Сельдерей",
    "Вишня", "Нут", "Перец чили", "Кокос", "Кукуруза", "Огурец", "Финик",
    "Баклажан", "Инжир", "Чеснок", "Имбирь", "Клубника", "Горлянка",
    "Виноград", "Стручковая фасоль", "Зелёный лук", "Помидор", "Киви",
    "Салат", "Лайм", "Дыня", "Гриб", "Репчатый лук", "Папайя", "Горох",
    "Персик", "Маринованный огурец", "Ананас", "Картофель", "Чернослив",
    "Тыква", "Редис", "Малина", "Батат", "Репа", "Арбуз", "Кабачок",
]


def classes_for(config):
    if config.get("class_set") == "five":
        return {**BASE_CLASSES, 5: "lemon"}
    if config.get("class_set") == "produce":
        return PRODUCE_CLASSES
    if config.get("seven_classes") or config.get("extra_fruits"):
        return SEVEN_CLASSES
    return BASE_CLASSES
