# Dark Store Shelf Planner

**Should a dark store move its shelves during the day?** A simulation of a 10-minute-delivery dark store that tests
whether moving products around as demand changes (milk in the morning, snacks in the evening, noodles at night)
beats a well-planned fixed layout, once the time spent moving stock is counted.

**Answer: no.** Over 21 test days with 4 pickers, the fixed layout took 108 s per order (3.2% late). Moving stock
during the day took 121 s (8.1% late), 12% slower, and a perfect forecast did not help.

Final year project, RV College of Engineering, Bengaluru.
Centre of Excellence for Logistics and Supply Chain Management, Dept. of Industrial Engineering and Management.
Raghav Mahawar (1RV23ME086), Naman Manoj Jain (1RV23EC083). Mentor: Dr M N Vijaya Kumar, Associate Professor.

## The app

One page with five tabs: The answer, Try it yourself (replay any test day with 3-6 pickers), Why it happens,
Busy and rainy days, About the study.

## Run it

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Rebuild the results

```
python core/experiments.py     # full experiments, 15-25 min, rewrites results/
python precompute.py           # rebuilds data/bundle.npz (~1 min)
pytest -q                      # app renders; live simulator matches the experiment results
```

## Folders

```
core/      simulation: store layout, demand, forecast, slotting, simulator, experiments
results/   experiment outputs (CSV) used by the app
data/      small bundle for the live simulator
ui/        cached data access for the app
tests/     smoke tests
```

## Deploy

Push this folder to GitHub and point Streamlit Community Cloud at `streamlit_app.py`. To keep the old link
(darkstore-slotting-lab.streamlit.app), replace the files in the existing repository; the app redeploys itself.

Orders are simulated because no Indian dark-store order data is public. Everything is seeded, so every number
can be regenerated exactly.
