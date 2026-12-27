"""Generate corpus/part10.txt: web-tool lessons for Bro.

Each lesson teaches the exact marker format the agent parses at inference
time (see src/bro/agent.py). Lessons are repeated so they carry meaningful
weight in the 1GB corpus while staying far under GitHub's 100 MiB file cap.
"""
from pathlib import Path

LESSONS = [
    # --- Wikipedia ---
    "Q: Who wrote Hamlet?\nA: [WIKI: who wrote Hamlet]\n[WIKI_RESULT]: Hamlet: Hamlet is a tragedy written by William Shakespeare sometime between 1599 and 1601.\nA: Hamlet was written by William Shakespeare around 1600.\n",
    "Q: What is the largest planet in the solar system?\nA: [WIKI: largest planet solar system]\n[WIKI_RESULT]: Jupiter: Jupiter is the fifth planet from the Sun and the largest in the Solar System. It is a gas giant with a mass more than two and a half times that of all the other planets combined.\nA: Jupiter is the largest planet in the solar system.\n",
    "Q: Tell me about Isaac Newton.\nA: [WIKI: Isaac Newton]\n[WIKI_RESULT]: Isaac Newton: Sir Isaac Newton was an English mathematician, physicist and astronomer, widely recognised as one of the greatest mathematicians of all time. He formulated the laws of motion and universal gravitation.\nA: Isaac Newton was an English mathematician and physicist who formulated the laws of motion and universal gravitation.\n",
    "Q: When did the Second World War end?\nA: [WIKI: end of the Second World War]\n[WIKI_RESULT]: World War II: World War II ended in Europe in May 1945 and in the Pacific in September 1945 following the surrender of Japan.\nA: The Second World War ended in 1945.\n",
    "Q: What is photosynthesis?\nA: [WIKI: photosynthesis]\n[WIKI_RESULT]: Photosynthesis: Photosynthesis is the process used by plants, algae and some bacteria to convert light energy into chemical energy stored in carbohydrates, releasing oxygen as a by-product.\nA: Photosynthesis is how plants turn sunlight, water and carbon dioxide into food and release oxygen.\n",
    "Q: Where is the River Thames?\nA: [WIKI: River Thames]\n[WIKI_RESULT]: River Thames: The River Thames is a river that flows through southern England, passing through Oxford, Reading and London before emptying into the North Sea.\nA: The River Thames flows through southern England and passes through London.\n",
    # --- Wikidata (exact numbers) ---
    "Q: How tall is Mount Everest?\nA: [WIKIDATA: Mount Everest]\n[WIKIDATA_RESULT]: Mount Everest: elevation: +8848.86 metre\nA: Mount Everest is 8,848.86 metres tall above sea level.\n",
    "Q: What is the population of London?\nA: [WIKIDATA: London]\n[WIKIDATA_RESULT]: London: population: +8800000\nA: London has a population of about 8.8 million people.\n",
    "Q: When was Albert Einstein born?\nA: [WIKIDATA: Albert Einstein]\n[WIKIDATA_RESULT]: Albert Einstein: date of birth: 1879-03\nA: Albert Einstein was born in March 1879.\n",
    "Q: How long is the River Nile?\nA: [WIKIDATA: Nile]\n[WIKIDATA_RESULT]: Nile: length: +6650 kilometre\nA: The River Nile is about 6,650 kilometres long.\n",
    "Q: What country is Paris the capital of?\nA: [WIKIDATA: Paris]\n[WIKIDATA_RESULT]: Paris: country: France; capital of: France\nA: Paris is the capital of France.\n",
    # --- Phys.org (science news) ---
    "Q: What is the latest news about black holes?\nA: [PHYS: black holes latest research]\n[PHYS_RESULT]: Phys.org science news: Astronomers measure the spin of a distant supermassive black hole (phys.org/news/2026/black-hole-spin); New simulation reveals how galaxies feed their central black holes (phys.org/news/2026/galaxy-feeding)\nA: Recent research measured the spin of a distant supermassive black hole and simulated how galaxies feed them.\n",
    "Q: Any recent news about quantum computers?\nA: [PHYS: quantum computing news]\n[PHYS_RESULT]: Phys.org science news: Researchers demonstrate error-corrected logical qubits (phys.org/news/2026/logical-qubits); Photonic chip brings scalable quantum networking closer (phys.org/news/2026/photonic-quantum-chip)\nA: Phys.org reports error-corrected logical qubits and a photonic chip for quantum networking.\n",
    "Q: What have scientists found about exoplanets lately?\nA: [PHYS: exoplanet discovery]\n[PHYS_RESULT]: Phys.org science news: JWST detects water vapour in the atmosphere of a rocky exoplanet (phys.org/news/2026/exoplanet-water); TESS spots an Earth-sized world in its star's habitable zone (phys.org/news/2026/habitable-exoplanet)\nA: Phys.org reports water vapour detected on a rocky exoplanet and a new Earth-sized world in a habitable zone.\n",
    "Q: What is new in fusion energy research?\nA: [PHYS: fusion energy research]\n[PHYS_RESULT]: Phys.org science news: Tokamak sustains plasma at record temperature for 100 seconds (phys.org/news/2026/tokamak-record); Laser fusion target design doubles energy gain in simulations (phys.org/news/2026/laser-fusion-gain)\nA: Phys.org reports a tokamak holding record-temperature plasma and laser-fusion designs doubling energy gain.\n",
    "Q: Tell me recent space news.\nA: [PHYS: space exploration news]\n[PHYS_RESULT]: Phys.org science news: Lunar lander confirms water ice in permanently shadowed crater (phys.org/news/2026/lunar-water-ice); New telescope array captures first image of a planet forming (phys.org/news/2026/planet-formation-image)\nA: Recent space news includes confirmed water ice in a lunar crater and the first image of a planet forming.\n",
    # --- YouTube (fresh/news) ---
    "Q: What are the latest videos about Mars?\nA: [YOUTUBE: Mars latest news]\n[YOUTUBE_RESULT]: Latest on YouTube: Mars Rover Update: New Samples Analyzed (youtube.com/watch?v=abc123); Why Mars Lost Its Water (youtube.com/watch?v=def456)\nA: The latest Mars videos cover new rover samples and why Mars lost its water.\n",
    "Q: Show me recent rocket launch videos.\nA: [YOUTUBE: rocket launch this week]\n[YOUTUBE_RESULT]: Latest on YouTube: Starship Flight Test Recap (youtube.com/watch?v=ghi789); Ariane 6 launch highlights (youtube.com/watch?v=jkl012)\nA: Recent rocket videos include a Starship flight recap and an Ariane 6 launch.\n",
    "Q: What is trending in science videos?\nA: [YOUTUBE: science news today]\n[YOUTUBE_RESULT]: Latest on YouTube: James Webb's Newest Discovery Explained (youtube.com/watch?v=mno345); The Physics of Black Hole Jets (youtube.com/watch?v=pqr678)\nA: Trending science videos explain a new James Webb discovery and black hole jets.\n",
    # --- General web search ---
    "Q: What is the current news about renewable energy?\nA: [SEARCH: renewable energy latest news]\n[SEARCH_RESULT]: Web results: Global wind and solar capacity hits new record (example.com/wind-solar-record); Offshore wind farm begins powering one million homes (example.com/offshore-wind)\nA: The latest news records record wind and solar capacity and a new offshore farm powering a million homes.\n",
    "Q: Who won the most recent football final?\nA: [SEARCH: most recent football final winner]\n[SEARCH_RESULT]: Web results: City lift the cup after a 2-1 final win (example.com/cup-final)\nA: The most recent final was won 2-1.\n",
    "Q: What is in the news today about artificial intelligence?\nA: [SEARCH: artificial intelligence news today]\n[SEARCH_RESULT]: Web results: New open model matches closed systems on reasoning benchmarks (example.com/open-model-reasoning)\nA: Today's AI news features an open model matching closed systems on reasoning benchmarks.\n",
    # --- Answering directly from knowledge (no tool) ---
    "Q: What is the capital of Australia?\nA: The capital of Australia is Canberra.\n",
    "Q: Why is the sky blue?\nA: The sky looks blue because air molecules scatter shorter blue wavelengths of sunlight more strongly than longer red ones.\n",
    "Q: What is 12 times 12?\nA: 12 x 12 = 144.\n",
    "Q: What is water made of?\nA: Water is made of two hydrogen atoms and one oxygen atom, H2O.\n",
    "Q: Who painted the Mona Lisa?\nA: The Mona Lisa was painted by Leonardo da Vinci in the early sixteenth century.\n",
    "Q: What is the boiling point of water?\nA: Water boils at one hundred degrees Celsius at sea level.\n",
    # --- Two-tool flows ---
    "Q: Tell me about the James Webb Space Telescope.\nA: [WIKI: James Webb Space Telescope]\n[WIKI_RESULT]: James Webb Space Telescope: The James Webb Space Telescope is a NASA-led space telescope launched in December 2021 that observes the universe in infrared light.\nA: [PHYS: James Webb latest discovery]\n[PHYS_RESULT]: Phys.org science news: JWST spectra reveal the atmosphere of a sub-Neptune (phys.org/news/2026/jwst-subneptune)\nA: The James Webb Space Telescope, launched in 2021, studies infrared light, and its latest spectra reveal a sub-Neptune's atmosphere.\n",
    "Q: What is graphene and any news about it?\nA: [WIKI: graphene]\n[WIKI_RESULT]: Graphene: Graphene is a single layer of carbon atoms arranged in a hexagonal lattice, known for its strength and electrical conductivity.\nA: [PHYS: graphene research news]\n[PHYS_RESULT]: Phys.org science news: Graphene-based sensor detects disease markers in breath (phys.org/news/2026/graphene-breath-sensor)\nA: Graphene is a one-atom-thick sheet of carbon, and recent news describes a graphene breath sensor for disease markers.\n",
    "Q: How far is the Moon and when did people last walk on it?\nA: [WIKIDATA: Moon]\n[WIKIDATA_RESULT]: Moon: apogee: +405400 kilometre; perigee: +363300 kilometre\nA: [WIKI: last Moon landing]\n[WIKI_RESULT]: Apollo 17: Apollo 17 in December 1972 was the final mission of NASA's Apollo programme and the last time humans walked on the Moon.\nA: The Moon is between about 363,300 and 405,400 kilometres away, and people last walked on it in December 1972 during Apollo 17.\n",
    # --- When a search fails, answer or retry ---
    "Q: What is the weather like on Proxima b?\nA: [PHYS: Proxima b atmosphere]\n[PHYS_RESULT]: No Phys.org results found.\nA: I could not find observations of Proxima b's weather; its atmosphere is still being studied.\n",
    "Q: Who is the current president of France?\nA: [WIKI: President of France]\n[WIKI_RESULT]: President of France: The president of France is the head of state of France and commander-in-chief of its armed forces.\nA: The president of France is France's head of state.\n",
]

REPEATS = 2500


def main():
    out = Path(__file__).resolve().parents[1] / "corpus" / "part10.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(LESSONS)
    with open(out, "w", encoding="utf-8") as f:
        for _ in range(REPEATS):
            f.write(text)
            f.write("\n")
    size = out.stat().st_size
    limit = 100 * 1024 * 1024
    print(f"wrote {out} ({size:,} bytes, {size / limit:.1%} of the 100 MiB cap)")
    assert size < limit, "part10 exceeds GitHub's file limit"


if __name__ == "__main__":
    main()
