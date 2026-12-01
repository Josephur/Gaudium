#!/usr/bin/env python3
"""make_prompts.py <out dir>: writes the prompt sets the tap captures run on.

  probes/NNN_<group>_<tag>.txt   prompts whose replies label themselves: prose in a named language, code in a
                                 named programming language, explanations with code blocks
  needle/NN.txt                  a long document of short, unrelated sections and a question one section answers
  needle/NN.json                 where that section is (character range of the section in the prompt)
Deterministic (a fixed seed). The texts are generated here; nothing is downloaded.
"""
import json
import os
import random
import sys

LANGS = {
    "en": ("English", "Write a short paragraph in English about {t}."),
    "de": ("German", "Schreibe einen kurzen Absatz auf Deutsch über {t}."),
    "fr": ("French", "Écris un court paragraphe en français sur {t}."),
    "es": ("Spanish", "Escribe un párrafo corto en español sobre {t}."),
    "zh": ("Chinese", "请用中文写一小段话，主题是：{t}。"),
}
TOPICS = {
    "en": ["the tides", "a winter market", "how bread rises", "an old bicycle", "the first day at a new job", "rain on a tin roof", "a chess opening",
           "migrating birds", "a mountain hut", "the smell of a library", "a night train", "learning to swim", "a broken clock", "street musicians",
           "a vegetable garden", "the northern lights", "a harbour at dawn", "moving to a new city", "a favourite teacher", "a power cut"],
    "de": ["die Gezeiten", "einen Wintermarkt", "wie Brot aufgeht", "ein altes Fahrrad", "den ersten Tag in einer neuen Arbeit", "Regen auf einem Blechdach",
           "eine Schacheröffnung", "Zugvögel", "eine Berghütte", "den Geruch einer Bibliothek", "einen Nachtzug", "das Schwimmenlernen", "eine kaputte Uhr",
           "Straßenmusiker", "einen Gemüsegarten", "das Nordlicht", "einen Hafen im Morgengrauen", "den Umzug in eine neue Stadt", "einen Lieblingslehrer", "einen Stromausfall"],
    "fr": ["les marées", "un marché d'hiver", "comment le pain lève", "un vieux vélo", "le premier jour dans un nouveau travail", "la pluie sur un toit de tôle",
           "une ouverture aux échecs", "les oiseaux migrateurs", "un refuge de montagne", "l'odeur d'une bibliothèque", "un train de nuit", "apprendre à nager",
           "une horloge cassée", "les musiciens de rue", "un potager", "les aurores boréales", "un port à l'aube", "déménager dans une nouvelle ville",
           "un professeur préféré", "une panne de courant"],
    "es": ["las mareas", "un mercado de invierno", "cómo sube el pan", "una bicicleta vieja", "el primer día en un trabajo nuevo", "la lluvia sobre un techo de chapa",
           "una apertura de ajedrez", "las aves migratorias", "un refugio de montaña", "el olor de una biblioteca", "un tren nocturno", "aprender a nadar",
           "un reloj roto", "los músicos callejeros", "un huerto", "la aurora boreal", "un puerto al amanecer", "mudarse a una ciudad nueva", "un profesor favorito", "un apagón"],
    "zh": ["潮汐", "冬天的集市", "面包为什么会发起来", "一辆旧自行车", "新工作的第一天", "雨打在铁皮屋顶上", "一种国际象棋开局", "候鸟", "山里的小屋", "图书馆的气味",
           "夜行列车", "学游泳", "一只坏掉的钟", "街头艺人", "一片菜园", "北极光", "黎明的港口", "搬到一座新城市", "最喜欢的老师", "一次停电"],
}
CODE_LANGS = ["Python", "Rust", "C", "JavaScript", "Go", "SQL", "Bash", "Java"]
CODE_TASKS = ["reverses a linked list", "counts the words in a text file", "checks whether a string is a palindrome", "merges two sorted arrays", "parses a CSV line with quoted fields",
              "computes the n-th Fibonacci number without recursion", "finds the longest common prefix of a list of strings", "implements a small LRU cache",
              "validates an IPv4 address", "bins numbers into a histogram", "removes duplicates from a list while keeping the order", "converts a Roman numeral to an integer"]
EXPLAIN = ["how a hash map handles collisions", "what a race condition is", "the difference between a process and a thread", "how binary search works", "what tail recursion is",
           "how a bloom filter works", "what an index does in a database", "how TLS agrees on a key", "why floating point addition is not associative", "what a memory leak is",
           "how garbage collection finds dead objects", "what backpressure means in a stream"]

NAMES = ["Verrin", "Oslet", "Marrow", "Tindal", "Quill", "Hask", "Brenner", "Ilse", "Corvan", "Dunmere", "Pellam", "Rooke", "Sable", "Thane", "Ulrica", "Vesper", "Wren", "Yarrow", "Zennor",
         "Aldous", "Brisco", "Calder", "Dray", "Esker", "Farrow", "Garnet", "Hollis", "Ingram", "Jessop", "Kestrel", "Lorne", "Mabry", "Nettle", "Orrin", "Pryce", "Quince", "Ravel", "Sorrel",
         "Tamsin", "Umber", "Vance", "Wick", "Yates", "Zeller", "Ashby", "Birch", "Cobb", "Dunne", "Ember", "Flint", "Gorse", "Heron", "Ives", "Jarrow", "Kell", "Loam", "Merrin", "Nash", "Oake"]
THINGS = ["lighthouse", "mill", "ferry", "observatory", "bakery", "clock tower", "signal box", "ice house", "tannery", "boatyard", "weir", "granary", "foundry", "printing shop", "smokehouse"]
TRADES = ["engineer", "mason", "carpenter", "surveyor", "clockmaker", "shipwright", "glassblower", "smith", "cooper", "wheelwright"]
MATERIALS = ["whale oil", "peat", "river reed", "grey slate", "oak beams", "tarred rope", "red brick", "copper sheet", "beeswax", "flax"]


def section(rng, i):
    place, who = rng.choice(NAMES), rng.choice(NAMES)
    thing, trade, mat = rng.choice(THINGS), rng.choice(TRADES), rng.choice(MATERIALS)
    year, n = rng.randrange(1710, 1930), rng.randrange(3, 97)
    text = (f"Section {i + 1}. The {thing} at {place} was built in {year} by the {trade} {who} {rng.choice(NAMES)}. "
            f"It was kept going with {mat}, and its ledger for the first winter lists {n} days of work. "
            f"Visitors were turned away on {rng.choice(['Mondays', 'feast days', 'market days', 'the first frost'])}, "
            f"and the door was painted {rng.choice(['green', 'ochre', 'black', 'white', 'blue'])} every {rng.choice(['spring', 'autumn', 'second year'])}.")
    q = f"In which year was the {thing} at {place} built, and by whom? Answer with the sentence from the document that says so."
    return text, q


def main(out):
    rng = random.Random(20261130)
    os.makedirs(f"{out}/probes", exist_ok=True)
    os.makedirs(f"{out}/needle", exist_ok=True)
    n = 0

    def put(group, tag, text):
        nonlocal n
        open(f"{out}/probes/{n:03d}_{group}_{tag}.txt", "w", encoding="utf-8").write(text)
        n += 1

    for lang, (_, tpl) in LANGS.items():
        for t in TOPICS[lang]:
            put("lang", lang, tpl.format(t=t))
    for task in CODE_TASKS:
        for cl in rng.sample(CODE_LANGS, 4):
            put("code", cl.lower(), f"Write a {cl} function that {task}. Give only the code in one code block, then one sentence about its running time.")
    for topic in EXPLAIN:
        put("mixed", "en", f"Explain {topic} in two short paragraphs, and include one small code example in a code block between them.")
        put("mixed", "en", f"Explain {topic} to a beginner in plain English, without any code.")
    # needles: 96 sections, the asked one early, in the middle and late
    for k, target in enumerate([7, 49, 88, 23, 71]):
        r2 = random.Random(1000 + k)
        secs = [section(r2, i) for i in range(96)]
        doc = "\n\n".join(s for s, _ in secs)
        prompt = f"Here is a document of short, unrelated sections.\n\n{doc}\n\n{secs[target][1]}"
        start = prompt.index(secs[target][0])
        open(f"{out}/needle/{k:02d}.txt", "w", encoding="utf-8").write(prompt)
        json.dump({"section": target + 1, "chars": [start, start + len(secs[target][0])], "prompt_chars": len(prompt)}, open(f"{out}/needle/{k:02d}.json", "w"))
    print(f"{n} probe prompts and 5 needle prompts in {out}")


if __name__ == "__main__":
    main(sys.argv[1])
