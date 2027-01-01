"""E-15 corpus: 8 themes x 8 sentences, held-out new facts, updated versions, paraphrases.

The sentences are test strings for the memory mechanics, not claims: the UPDATES change a
number or a word on purpose (an update has to differ from the stored text) and several are
not true.
"""
import zlib

import numpy as np

THEMES = [
    ("electric cars", [
        "Electric cars store energy in lithium-ion battery packs and drive the wheels with electric motors instead of a combustion engine.",
        "A fast charger can add most of an electric car's range in about thirty minutes, while home charging takes several hours.",
        "Regenerative braking lets an electric vehicle recover energy when slowing down and send it back into the battery.",
        "Range anxiety is the fear of running out of charge before reaching a charger, and it makes some buyers hesitate to switch.",
        "Electric motors deliver full torque from standstill, which is why many electric cars accelerate so quickly.",
        "Cold weather reduces the driving range of an electric car because the battery is less efficient and the cabin needs heating.",
        "Battery packs are usually mounted in the floor of the car, which lowers the center of gravity and improves handling.",
        "Heat pumps in modern electric cars warm the cabin using less energy than a simple resistive heater.",
    ]),
    ("cooking", [
        "Sourdough bread rises slowly because wild yeast and bacteria in the starter ferment the flour over many hours.",
        "Searing meat in a very hot pan creates a brown crust through the Maillard reaction and adds deep savory flavor.",
        "A good tomato sauce simmers gently for an hour so that the acidity softens and the sweetness comes through.",
        "Fresh pasta cooks in two or three minutes, and salted cooking water helps the sauce cling to it.",
        "Resting a roasted chicken for fifteen minutes lets the juices settle so the meat stays moist when carved.",
        "Whisking egg whites with a little acid makes a stable foam that gives meringues and souffles their lift.",
        "Toasting spices in a dry pan for a minute releases their oils and makes the dish smell and taste stronger.",
        "A cast iron pan holds heat well and, when seasoned with oil, becomes naturally non-stick over time.",
    ]),
    ("astronomy", [
        "A light-year is the distance light travels in one year, which is about nine and a half trillion kilometres.",
        "Neutron stars are the collapsed cores of massive stars and are so dense that a teaspoon of matter would weigh billions of tonnes.",
        "The James Webb Space Telescope observes in infrared light, which lets it see through dust and detect the earliest galaxies.",
        "Jupiter's Great Red Spot is a storm larger than Earth that has been raging for at least two centuries.",
        "The Moon is slowly drifting away from Earth at about four centimetres per year.",
        "A solar eclipse happens when the Moon passes between the Sun and Earth and blocks the Sun's light from part of the planet.",
        "Black holes form when very massive stars collapse and their gravity becomes so strong that not even light can escape.",
        "Mars appears red because its surface is covered with dust rich in iron oxide, which is the same compound as rust.",
    ]),
    ("memory and learning", [
        "Sparse distributed memory stores a pattern in many nearby locations so that a noisy or partial cue can still recall the whole item.",
        "Sleep helps consolidate memories by replaying the day's experiences, which strengthens important ones and links them to older knowledge.",
        "Catastrophic forgetting happens when a neural network trained on new data loses what it learned from earlier data.",
        "Spaced repetition improves long-term retention because reviewing material just before it is forgotten strengthens the memory most.",
        "The hippocampus helps form new episodic memories, while long-term knowledge gradually settles into the cortex.",
        "Retrieval practice, such as testing yourself, strengthens memory more than simply rereading the same material.",
        "Working memory can hold only a handful of items at once, which limits how much information we can process at the same moment.",
        "Associative memory lets a partial cue, like a familiar smell, bring back a whole scene from the past.",
    ]),
    ("weather", [
        "A cold front pushes warm air upward and often brings a band of showers followed by cooler, clearer weather.",
        "Hurricanes draw their energy from warm ocean water and weaken quickly once they move over land.",
        "Fog forms when air near the ground cools to its dew point and the water vapor condenses into tiny droplets.",
        "The jet stream is a fast river of air high in the atmosphere that steers weather systems across continents.",
        "Lightning heats the air around it to several times the temperature of the surface of the Sun, and the sudden expansion creates thunder.",
        "Snowflakes take their six-sided shape from the way water molecules arrange themselves as they freeze.",
        "El Nino is a warming of the tropical Pacific Ocean that shifts rainfall patterns around the world.",
        "Rain shadows occur when mountains force moist air to rise and drop its water, leaving dry land on the far side.",
    ]),
    ("gardening", [
        "Tomato plants need at least six hours of direct sun each day and regular watering to produce a good harvest.",
        "Compost made from kitchen scraps and dry leaves enriches the soil and helps it hold water.",
        "Planting marigolds near vegetables can help keep some garden pests away.",
        "Most vegetable seeds germinate best when the soil is warm and kept evenly moist but not soaked.",
        "Pruning fruit trees in late winter removes dead wood and encourages strong growth in spring.",
        "Mulch spread around plants keeps the soil cool, reduces weeds and slows evaporation in summer.",
        "Rotating where you plant each crop from year to year reduces disease and keeps soil nutrients balanced.",
        "Bees pollinate many fruits and vegetables, so planting flowers nearby increases the size of the harvest.",
    ]),
    ("music", [
        "A violin is tuned in perfect fifths, and its four strings are played with a bow strung with horsehair.",
        "A major chord sounds bright because it combines a root note, a major third and a perfect fifth.",
        "The tempo of a piece is its speed, and musicians often mark it in beats per minute.",
        "A piano has eighty-eight keys, and the strings inside are struck by felt hammers when a key is pressed.",
        "Rhythm is organized into bars, and the time signature tells you how many beats each bar holds.",
        "Vibrato is a small, rapid variation in pitch that singers and string players use to add warmth to a note.",
        "An orchestra is usually arranged in sections of strings, woodwinds, brass and percussion.",
        "A fugue is a piece in which a short melody is introduced by one voice and then imitated by the others.",
    ]),
    ("bridges and buildings", [
        "Suspension bridges hang the deck from cables that are anchored at both ends and carried over tall towers.",
        "Arch bridges carry their load by pushing it outward and downward along the curve into the abutments at each end.",
        "Concrete is strong under compression but weak in tension, so it is reinforced with steel bars inside.",
        "The Roman aqueducts used arches to carry water across valleys over long distances.",
        "Skyscrapers resist wind by using a stiff central core and by damping the swaying of the upper floors.",
        "A cantilever bridge is built from sections that extend outward from supports without anything holding up the far end.",
        "Expansion joints in a bridge let the structure lengthen in summer heat and shorten in winter without cracking.",
        "Gothic cathedrals used flying buttresses to carry the weight of the roof outside the walls, which allowed tall windows.",
    ]),
]

# Paraphrases of items 0 and 1 of every theme: (theme, item) -> text
PARAPHRASES = {
    (0, 0): "Battery-powered cars keep their energy in lithium-ion packs and turn the wheels with electric motors, so there is no combustion engine.",
    (0, 1): "Charging at home takes hours, but a rapid public charger can restore most of an electric car's range in around half an hour.",
    (1, 0): "Bread made with a sourdough starter rises slowly, since wild yeasts and bacteria ferment the dough for many hours.",
    (1, 1): "When meat is browned in a scorching pan, the Maillard reaction builds a flavorful crust.",
    (2, 0): "One light-year is the distance that light covers in a year, roughly nine and a half trillion kilometres.",
    (2, 1): "Neutron stars, the leftover cores of giant stars, are incredibly dense; a spoonful of them would weigh billions of tonnes.",
    (3, 0): "In a sparse distributed memory each pattern is written into many neighboring locations, so even a partial or noisy cue can bring back the full item.",
    (3, 1): "During sleep the brain replays recent experiences, which consolidates important memories and connects them with older knowledge.",
    (4, 0): "When a cold front arrives, warm air is lifted, so showers often come first and then cooler, clearer skies.",
    (4, 1): "Hurricanes get their power from warm sea water and lose strength fast when they reach land.",
    (5, 0): "For a good tomato harvest the plants want six or more hours of full sun daily and steady watering.",
    (5, 1): "Mixing kitchen scraps with dry leaves makes compost that feeds the soil and helps it keep water.",
    (6, 0): "The four strings of a violin are tuned a perfect fifth apart, and the player draws a horsehair bow across them.",
    (6, 1): "Combine a root, a major third and a perfect fifth and you get a major chord, which sounds bright.",
    (7, 0): "A suspension bridge's deck is held up by cables that run over high towers and are anchored at each end.",
    (7, 1): "An arch bridge sends its load outward and downward along the curve into the supports at either end.",
}

# Held-out facts stored after the base set (one per theme).
NEW_FACTS = [
    "Many electric cars can be updated over the air, so new features arrive as software without a visit to the garage.",
    "Kneading dough develops gluten, the network of proteins that gives bread its chewy structure.",
    "Saturn's rings are made mostly of ice particles that range in size from dust grains to boulders.",
    "Emotional events are often remembered more vividly because the amygdala strengthens their storage.",
    "A barometer measures air pressure, and a falling reading usually warns of approaching rain.",
    "Raised garden beds warm up faster in spring and drain better than soil at ground level.",
    "A metronome clicks at a steady tempo and helps musicians practice keeping time.",
    "Truss bridges use triangles of steel or timber because a triangle cannot change shape under load.",
]

# Updated versions of one stored item per theme: (theme, item) -> new text
UPDATES = {
    (0, 1): "A fast charger can add most of an electric car's range in about fifteen minutes, while home charging takes several hours.",
    (1, 4): "Resting a roasted chicken for ten minutes lets the juices settle so the meat stays moist when carved.",
    (2, 4): "The Moon is slowly drifting away from Earth at about two centimetres per year.",
    (3, 6): "Working memory can hold only about four items at once, which limits how much information we can process at the same moment.",
    (4, 1): "Hurricanes draw their energy from warm ocean water and weaken slowly even after they move over land.",
    (5, 0): "Tomato plants need at least eight hours of direct sun each day and regular watering to produce a good harvest.",
    (6, 3): "A piano has eighty-four keys, and the strings inside are struck by felt hammers when a key is pressed.",
    (7, 6): "Expansion joints in a bridge let the structure lengthen in summer heat and shorten in winter, and they must be cleaned every year.",
}

KEEP_FRACTIONS = (0.7, 0.5, 0.3)
N_DRAWS = 3


def dropout_cue(text, keep, draw):
    """Keep a fixed fraction of the words (order preserved), deterministic for (text, keep, draw)."""
    words = text.split()
    k = max(1, int(round(keep * len(words))))
    rng = np.random.default_rng([zlib.crc32(text.encode("utf-8")), int(round(keep * 100)), draw])
    idx = np.sort(rng.choice(len(words), size=k, replace=False))
    return " ".join(words[i] for i in idx)


def all_texts():
    """Every text that has to be embedded, in a stable order, without duplicates."""
    texts = []
    for _, sents in THEMES:
        texts += sents
    for _, sents in THEMES:
        for s in sents:
            for keep in KEEP_FRACTIONS:
                for d in range(N_DRAWS):
                    texts.append(dropout_cue(s, keep, d))
    texts += list(PARAPHRASES.values()) + NEW_FACTS + list(UPDATES.values())
    seen, out = set(), []
    for t in texts:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


if __name__ == "__main__":
    t = all_texts()
    print(len(t), "texts;", sum(len(s) for _, s in THEMES), "stored items")
    print(dropout_cue(THEMES[0][1][0], 0.5, 0))
