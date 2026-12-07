# Starter knowledge base. Statements are short paraphrases written for this
# project; always check the linked organisation for the authoritative wording.
# Add your own with: python seed_data.py add "Source" "topic" "statement"

SOURCES = [
    ("WHO", "https://www.who.int", 0.95),
    ("NASA", "https://www.nasa.gov", 0.95),
    ("United Nations", "https://www.un.org", 0.92),
    ("CIA World Factbook", "https://www.cia.gov/the-world-factbook/", 0.85),
    ("Government of Rwanda", "https://www.gov.rw", 0.85),
]

FACTS = [
    ("WHO", "health", "Vaccines do not cause autism; large studies in many countries found no link."),
    ("WHO", "health", "Measles is a highly contagious viral disease that two doses of vaccine prevent."),
    ("WHO", "health", "Antibiotics do not work against viruses such as the common cold and influenza."),
    ("WHO", "health", "COVID-19 vaccines do not change a person's DNA."),
    ("WHO", "health", "5G mobile networks do not spread viruses, because radio waves cannot carry them."),
    ("WHO", "health", "Drinking bleach does not prevent or cure any disease and can seriously harm you."),
    ("WHO", "health", "Washing hands with soap reduces the spread of infections such as diarrhoea."),
    ("WHO", "health", "Malaria is passed to people by the bite of infected female Anopheles mosquitoes."),
    ("NASA", "climate", "Earth's average surface temperature has risen by about 1.1 degrees Celsius since the late 1800s."),
    ("NASA", "space", "Apollo 11 landed the first humans on the Moon on 20 July 1969."),
    ("NASA", "space", "Twelve astronauts walked on the Moon between 1969 and 1972."),
    ("NASA", "space", "The Earth is a slightly flattened sphere, not flat."),
    ("NASA", "space", "Mercury is the planet closest to the Sun."),
    ("NASA", "space", "The Great Wall of China cannot be seen with the naked eye from the Moon."),
    ("United Nations", "world", "The United Nations recognises 54 countries in Africa."),
    ("United Nations", "world", "The world population passed 8 billion people in November 2022."),
    ("United Nations", "history", "The genocide against the Tutsi in Rwanda took place in 1994 and lasted about 100 days."),
    ("CIA World Factbook", "geography", "Kigali is the capital of Rwanda."),
    ("CIA World Factbook", "geography", "Mount Everest is the highest mountain above sea level at about 8849 metres."),
    ("Government of Rwanda", "geography", "Rwanda has 30 districts."),
]


def add_cli():
    import sys
    from db import add_fact
    if len(sys.argv) != 5 or sys.argv[1] != "add":
        print("usage: python seed_data.py add <source> <topic> <statement>")
        return
    _, _, source, topic, statement = sys.argv
    result = add_fact(source, topic, statement)
    if result == "unknown_source":
        print(f"Unknown source '{source}'. Add it to the sources table first.")
    elif result == "exists":
        print("That fact already exists.")
    else:
        print("added.")


if __name__ == "__main__":
    add_cli()
