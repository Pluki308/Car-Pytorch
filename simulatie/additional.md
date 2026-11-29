Ik heb `car_sim.py` gemaakt, een simulatie in één bestand. Installeer eerst `pip install numpy pygame`, daarna kun je hem zo starten:

- `python car_sim.py` om zelf te rijden met pijltjes of WASD. R reset, T zet het spoor aan of uit, ESC stopt.
- `python car_sim.py --demo` laat een simpele regel-gebaseerde agent rijden. Die is alleen bedoeld als voorbeeld van de interface en botst nog wel.

**Wat erin zit**
- Bovenaanzicht met muren, de auto (gele voorkant) en een straal van elke sensor naar de dichtstbijzijnde muur. De kleur gaat van groen naar rood naarmate de muur dichterbij komt. Het zijpaneel toont de afstanden in cm.
- De auto heeft jouw maten (28 × 10 cm) en maximaal 0,4 m/s. Hij haalt die snelheid in 0,3 s en draait om het voorwiel aan de kant waar je heen stuurt.
- Sensorhoeken: links −47°, vooruit 0°, rechts +30°.
- Bij een botsing blijft de auto voor de muur staan.
- De arena van 4 × 3 m (twee tussenmuren en een blok) staat in `make_default_walls()`. Je kunt ook je eigen lijst muursegmenten `(x1, y1, x2, y2)` meegeven aan `CarEnv`.

**Voor je AI-model**
`CarEnv` werkt zoals Gymnasium: `reset()` en `step(actie)` geven `obs, reward, terminated, truncated, info` terug. Het venster is optioneel, dus je kunt headless trainen.
- Observatie: `[links, vooruit, rechts]`, genormaliseerd naar 0..1. De afstanden in meter staan in `info["distances_m"]`.
- Actie: `[gas, sturen]`, allebei van −1 tot 1. Of een geheel getal 0–6 voor discrete acties (stop, vooruit, vooruit-links, enzovoort).
- Beloning: standaard de afgelegde afstand vooruit, en −1 bij een botsing. Overschrijf `compute_reward()` voor je eigen beloning.
- `CarEnv(randomize_start=True)` start elke episode op een willekeurige plek, handig tegen overfitten op één route. `sensor_noise_std` in `CarConfig` voegt ruis toe aan de sensoren.
- `run_agent(agent, ...)` laat elk object met een `act(obs)`-methode rijden.

**Aannames, check of ze kloppen**
- Ik heb "draait in 1,5 s" gelezen als een volledige 360° in 1,5 s (240°/s). Anders pas je `turn_time_360` aan.
- De sensoren zitten op het midden van de voorkant. Dat staat in `sensor_forward_offset` en `sensor_lateral_offset`.
- Het maximale sensorbereik heb ik op 2 m gezet (`sensor_max_range`). Pas dat aan aan je echte sensoren.
- Als je tegelijk gas geeft en stuurt, draait de auto om het voorwiel en rijdt hij ook door.

Ik heb de simulatie headless getest: de sensorwaarden kloppen met handmatig uitgerekende afstanden en de acceleratie en de draaitijd komen overeen met je specs. Het venster zelf (pygame) heb ik niet kunnen draaien. Als daar iets raars in zit, laat het maar weten.