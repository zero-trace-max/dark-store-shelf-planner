"""Dark Store Shelf Planner - should a dark store rearrange its shelves during the day?

Final year project, RV College of Engineering, Bengaluru
Centre of Excellence for Logistics and Supply Chain Management, Dept. of IEM.
Raghav Mahawar (1RV23ME086) and Naman Manoj Jain (1RV23EC083). Mentor: Dr M N Vijaya Kumar.

One page, six tabs. Simulation code lives in core/, cached data access in ui/data.py.
Phase 2 tables (results/p2_*.csv) come from phase2/run_phase2.py in the project code.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.data import ROOT, bundle, csv, day_info, hour_category, simulate, test_days

st.set_page_config(page_title="Dark Store Shelf Planner", page_icon=str(ROOT / "assets" / "rvce_logo.png"),
                   layout="centered")

GREEN, RED, GREY, BLUE = "#1B7F5A", "#C0392B", "#A6ADA9", "#2E5E9E"
TARGET = 180  # seconds allowed to pick and pack one order

NAMES = {
    "random": "Random shelves",
    "static_abc": "Best-sellers near the desk",
    "static_abc_affinity": "Best-sellers + items bought together",
    "static_local_search": "Fixed layout (optimised)",
    "dynamic_forecast": "Moving stock during the day",
    "dynamic_perfect_info": "Moving stock, perfect forecast",
}

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 820px;}
div[data-testid="stMetricValue"] {font-size: 2rem;}
.answer {font-size: 1.15rem; line-height: 1.6; margin: .2rem 0 1.2rem 0;}
.small {color: #5f6b66; font-size: .85rem;}
</style>""", unsafe_allow_html=True)


def chart(fig, height=360, ytitle=None, xtitle=None):
    fig.update_layout(template="simple_white", height=height, margin=dict(l=10, r=10, t=30, b=10),
                      font=dict(size=13), legend=dict(orientation="h", y=1.08, x=0),
                      showlegend=len(fig.data) > 1)
    if ytitle:
        fig.update_yaxes(title_text=ytitle)
    if xtitle:
        fig.update_xaxes(title_text=xtitle)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def target_line(fig, horizontal=True):
    if horizontal:
        fig.add_hline(y=TARGET, line_dash="dash", line_width=2, line_color=RED, layer="above", annotation_text="3-minute target",
                      annotation_position="top right", annotation_font_color=RED)
    else:
        fig.add_vline(x=TARGET, line_dash="dash", line_width=2, line_color=RED, layer="above", annotation_text="3-minute target",
                      annotation_position="top", annotation_font_color=RED)


s = csv("e1_policy_summary").set_index("policy")
fixed, moving, perfect = s.loc["static_local_search"], s.loc["dynamic_forecast"], s.loc["dynamic_perfect_info"]

st.title("Should a dark store move its shelves during the day?")
st.markdown(
    f'<div class="answer"><b>No.</b> We simulated a 10-minute-delivery dark store for 84 days. Moving products around '
    f'as demand changed made orders <b>{moving.vs_best_static_pct:.0f}% slower</b> than keeping a well-planned layout fixed, '
    f'because the same workers who pick orders have to do the moving. In Phase 2 we rebuilt the store from two '
    f'Bengaluru dark stores and got the same answer.</div>', unsafe_allow_html=True)

tab_answer, tab_try, tab_why, tab_tough, tab_p2, tab_about = st.tabs(
    ["The answer", "Try it yourself", "Why it happens", "Busy and rainy days", "Phase 2: real stores", "About the study"])

# ---------------------------------------------------------------- The answer
with tab_answer:
    c1, c2, c3 = st.columns(3)
    c1.metric("Fixed layout", f"{fixed.mean_fulfil:.0f} s", f"{fixed.sla_breach_rate * 100:.1f}% orders late",
              delta_color="off", delta_arrow="off", border=True)
    c2.metric("Moving stock in the day", f"{moving.mean_fulfil:.0f} s", f"{moving.sla_breach_rate * 100:.1f}% orders late",
              delta_color="off", delta_arrow="off", border=True)
    c3.metric("Moving, perfect forecast", f"{perfect.mean_fulfil:.0f} s", "no better", delta_color="off", delta_arrow="off", border=True)
    st.caption("Average time to pick and pack one order, over 21 test days with 4 pickers.")

    order = ["random", "static_abc_affinity", "dynamic_perfect_info", "dynamic_forecast", "static_abc", "static_local_search"]
    colour = {"static_local_search": GREEN, "dynamic_forecast": RED, "dynamic_perfect_info": RED}
    fig = go.Figure(go.Bar(y=[NAMES[p] for p in order], x=[s.loc[p, "mean_fulfil"] for p in order], orientation="h",
                           marker_color=[colour.get(p, GREY) for p in order],
                           text=[f"{s.loc[p, 'mean_fulfil']:.0f} s" for p in order], textposition="outside", cliponaxis=False))
    target_line(fig, horizontal=False)
    fig.update_xaxes(range=[0, 235])
    fig.update_layout(showlegend=False)
    chart(fig, 340, xtitle="seconds per order (lower is better)")

    st.markdown("**In plain words:** think of a delivery-only kirana shop. Moving milk to the front in the morning and "
                "chips to the front in the evening sounds smart, but the helper who moves the boxes is the same person "
                "packing orders. The time lost moving boxes is more than the walking it saves.")

# ---------------------------------------------------------------- Try it yourself
with tab_try:
    st.write("Pick a day and the number of pickers. The simulator replays every order of that day both ways and times each one.")
    days = test_days()

    def label(d):
        info = day_info(d)
        extra = " (rain)" if info["rain"] else (" (weekend)" if info["weekend"] else "")
        return f"Day {d - days[0] + 1}{extra}"

    c1, c2 = st.columns(2)
    day = c1.selectbox("Test day", days, index=7, format_func=label)
    pickers = c2.select_slider("Pickers on shift", options=[3, 4, 5, 6], value=4)

    with st.spinner("Replaying every order..."):
        a = simulate(day, "static_local_search", pickers)
        b = simulate(day, "dynamic_forecast", pickers)
    gap = (b["mean"] / a["mean"] - 1) * 100

    c1, c2, c3 = st.columns(3)
    c1.metric("Fixed layout", f"{a['mean']:.0f} s", f"{a['breach'] * 100:.1f}% late", delta_color="off", delta_arrow="off", border=True)
    c2.metric("Moving stock", f"{b['mean']:.0f} s", f"{b['breach'] * 100:.1f}% late", delta_color="off", delta_arrow="off", border=True)
    c3.metric("Moving stock is", f"{abs(gap):.0f}% {'slower' if gap > 0 else 'faster'}",
              f"{b['move_s'] / 60:.0f} min spent moving", delta_color="off", delta_arrow="off", border=True)

    windows = ["5-7 am", "7-9 am", "9-11 am", "11-1 pm", "1-3 pm", "3-5 pm", "5-7 pm", "7-9 pm", "9-11 pm", "11-1 am", "1-2 am"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=windows, y=a["by_bucket"], name="Fixed layout", mode="lines+markers", line=dict(color=GREEN, width=3)))
    fig.add_trace(go.Scatter(x=windows, y=b["by_bucket"], name="Moving stock", mode="lines+markers", line=dict(color=RED, width=3)))
    target_line(fig)
    chart(fig, 340, ytitle="seconds per order")
    st.caption(f"{a['orders']} orders on this day. Each point is the average for that 2-hour window.")

# ---------------------------------------------------------------- Why it happens
with tab_why:
    st.subheader("1. Where products sit matters a lot")
    e0 = csv("e0_static_layouts").set_index("layout")
    walk = [("Random shelves", e0.loc["random", "train_tour_m"], GREY),
            ("Best-sellers near the desk", e0.loc["abc", "train_tour_m"], BLUE),
            ("+ items bought together", e0.loc["abc_affinity", "train_tour_m"], GREY),
            ("Optimised fixed layout", e0.loc["abc_local_search", "train_tour_m"], GREEN)]
    fig = go.Figure(go.Bar(x=[w[0] for w in walk], y=[w[1] for w in walk], marker_color=[w[2] for w in walk],
                           text=[f"{w[1]:.0f} m" for w in walk], textposition="outside", cliponaxis=False))
    fig.update_layout(showlegend=False)
    chart(fig, 300, ytitle="metres walked per order")
    r, ab, af, ls = (e0.loc[k, "train_tour_m"] for k in ("random", "abc", "abc_affinity", "abc_local_search"))
    st.write(f"Putting best-sellers near the packing desk cuts walking by **{(1 - ab / r) * 100:.0f}%**, and fine-tuning "
             f"with real order baskets saves **{(1 - ls / ab) * 100:.0f}%** more. Keeping items that are bought together "
             f"side by side makes it **{(af / ab - 1) * 100:.0f}% worse**, because the aisles are long and close together.")

    st.subheader("2. What people buy changes through the day")
    hc = hour_category()
    hours = [h for h in list(range(5, 24)) + [0, 1] if h in hc.index]
    hc = hc.loc[hours]
    share = hc.div(hc.sum(axis=1), axis=0) * 100
    groups = {"Milk, bread and eggs": (["dairy", "bakery_eggs"], BLUE),
              "Snacks and cold drinks": (["snacks", "beverages_cold", "confectionery"], "#D68910"),
              "Noodles and ice cream": (["instant_food", "frozen_dessert"], RED)}
    fig = go.Figure()
    for name, (cols, col) in groups.items():
        fig.add_trace(go.Scatter(x=[f"{h}:00" for h in hours], y=share[cols].sum(axis=1), name=name, mode="lines",
                                 line=dict(color=col, width=3)))
    chart(fig, 320, ytitle="% of items picked")
    top = bundle()["top100"]
    overlap = len(set(top[1]) & set(top[6]))
    st.write(f"Only **{overlap} of the 100** best-sellers at 7-9 am are still best-sellers at 5-7 pm. "
             "This is why moving stock during the day sounds like a good idea.")

    st.subheader("3. But every move costs picking time")
    e3 = csv("e3_move_pricing")
    lab = {1.0: "real cost", 0.5: "half", 0.25: "quarter", 0.1: "tenth", 0.0: "free"}
    fig = go.Figure(go.Bar(x=[lab[t] for t in e3.threshold], y=e3.vs_static_pct, marker_color=RED,
                           text=[f"{v:.0f} moves/day" for v in e3.moves_per_day], textposition="outside", cliponaxis=False))
    fig.update_layout(showlegend=False)
    chart(fig, 300, ytitle="% slower than fixed layout", xtitle="how cheap the system thinks a move is")
    st.write("Each move takes a picker 30-60 seconds. At the real cost the system makes only about 15 moves a day and "
             "nothing changes. The cheaper it thinks moves are, the more it moves, and the slower orders get.")

# ---------------------------------------------------------------- Busy and rainy days
with tab_tough:
    e7 = csv("e7_staffing")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[f"{p} pickers" for p in e7.pickers], y=e7.static_mean_fulfil, name="Fixed layout", marker_color=GREEN,
                         text=[f"{v:.0f}" for v in e7.static_mean_fulfil], textposition="outside", cliponaxis=False))
    fig.add_trace(go.Bar(x=[f"{p} pickers" for p in e7.pickers], y=e7.dynamic_mean_fulfil, name="Moving stock", marker_color=RED,
                         text=[f"{v:.0f}" for v in e7.dynamic_mean_fulfil], textposition="outside", cliponaxis=False))
    target_line(fig)
    chart(fig, 340, ytitle="seconds per order")
    st.write(f"With only 3 pickers, moving stock made orders **{-e7.improvement_pct.iloc[0]:.0f}% slower**. "
             f"With 6 pickers the gap shrinks to {-e7.improvement_pct.iloc[-1]:.0f}%. When staff are short, every minute "
             "spent moving stock hurts most.")

    e5 = csv("e5_rain").set_index(["policy", "raining"])
    c1, c2 = st.columns(2)
    c1.metric("Rain days, fixed layout", f"{e5.loc[('static_local_search', True), 'mean_fulfil']:.0f} s", border=True)
    c2.metric("Rain days, moving stock", f"{e5.loc[('dynamic_forecast', True), 'mean_fulfil']:.0f} s", border=True)
    st.caption("Rain brings more orders. The fixed layout still copes better.")


# ---------------------------------------------------------------- Phase 2: real stores
with tab_p2:
    st.write("We visited a Zepto store in central Bengaluru and a Blinkit store in Basavanagudi, checked public Zepto and "
             "Blinkit product data against what they told us, and rebuilt the model at full size: 6,000 products, "
             "20 aisles, 7-shelf racks, 3,000 orders a day, 24 hours. Then we ran every test again.")
    p = csv("p2_e1_policy_summary").set_index("policy")
    abc, rnd = p.loc["ABC (fixed)"], p.loc["Random"]
    moving_keys = ["Dynamic, moved by pickers", "Dynamic, inventory team", "Lull-time moves", "Overnight moves"]
    best_move = min(moving_keys, key=lambda k: p.loc[k, "mean_fulfil"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Fast sellers near the desk", f"{abc.mean_fulfil:.0f} s", f"{abc.late_pct:.1f}% orders late",
              delta_color="off", delta_arrow="off", border=True)
    c2.metric("Best way of moving stock", f"{p.loc[best_move, 'mean_fulfil']:.0f} s", "no faster",
              delta_color="off", delta_arrow="off", border=True)
    c3.metric("Random shelves", f"{rnd.mean_fulfil:.0f} s", f"{rnd.late_pct:.1f}% orders late",
              delta_color="off", delta_arrow="off", border=True)
    names = {"Random": "Random shelves", "ABC (fixed)": "Fast sellers near desk", "Optimised fixed": "Optimised fixed layout",
             "Dynamic, moved by pickers": "Move stock: pickers", "Dynamic, inventory team": "Move stock: inventory team",
             "Lull-time moves": "Move stock: afternoon lull", "Overnight moves": "Move stock overnight"}
    order = sorted(names, key=lambda k: -p.loc[k, "mean_fulfil"])
    colour = {k: RED for k in moving_keys}
    colour["ABC (fixed)"] = GREEN
    fig = go.Figure(go.Bar(y=[names[k] for k in order], x=[p.loc[k, "mean_fulfil"] for k in order], orientation="h",
                           marker_color=[colour.get(k, GREY) for k in order],
                           text=[f"{p.loc[k, 'mean_fulfil']:.0f} s" for k in order], textposition="outside", cliponaxis=False))
    target_line(fig, horizontal=False)
    fig.update_xaxes(range=[0, 300])
    chart(fig, 340, xtitle="seconds per order, 7 test days, 10 pickers")

    st.subheader("Staffing matters more than shelves")
    st7 = csv("p2_e7_staffing_summary").set_index(["pickers", "policy"])
    fig = go.Figure()
    for key, nm, col in [("ABC (fixed)", "Fixed layout", GREEN), ("Dynamic, moved by pickers", "Moving stock", RED)]:
        vals = [st7.loc[(c, key), "mean_fulfil"] for c in (7, 10, 14)]
        fig.add_trace(go.Bar(x=["7 pickers", "10 pickers", "14 pickers"], y=vals, name=nm, marker_color=col,
                             text=[f"{v:.0f}" for v in vals], textposition="outside", cliponaxis=False))
    target_line(fig)
    chart(fig, 320, ytitle="seconds per order")
    st.write(f"With 7 pickers, **{st7.loc[(7, 'ABC (fixed)'), 'late_pct']:.0f}%** of orders take over 3 minutes; "
             f"with 10 pickers only **{st7.loc[(10, 'ABC (fixed)'), 'late_pct']:.1f}%** do.")

    st.subheader("Pickers by the hour")
    pl = csv("p2_e9_staffing_plan")
    ps = csv("p2_e9_staffing_plan_summary").set_index("plan")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=pl.block, y=pl.pickers_plan, name="Pickers by time of day", marker_color=GREEN,
                         text=pl.pickers_plan, textposition="outside", cliponaxis=False))
    fig.add_trace(go.Bar(x=pl.block, y=pl.pickers_flat, name="10 pickers all day", marker_color=GREY))
    chart(fig, 320, ytitle="pickers on shift")
    a, b = ps.loc["10 pickers all day"], ps.loc["Pickers by time of day"]
    c1, c2 = st.columns(2)
    c1.metric("Picker-hours a day", f"{b.picker_hours:.0f}", f"{(1 - b.picker_hours / a.picker_hours) * 100:.0f}% fewer than {a.picker_hours:.0f}",
              delta_color="off", delta_arrow="off", border=True)
    c2.metric("Orders over 3 minutes", f"{b.late_pct:.1f}%", f"down from {a.late_pct:.1f}%", delta_color="off", delta_arrow="off", border=True)

    st.subheader("Does the model behave like the stores?")
    v = csv("p2_validation").rename(columns={"check": "What we checked", "field": "What the stores said", "model": "What the model gives"})
    st.table(v.set_index("What we checked"))
    with st.expander("What the two stores told us"):
        st.table(csv("p2_store_visits").set_index("topic"))
    with st.expander("Rainy days and bigger baskets"):
        st.table(csv("p2_e5_busy_days").round(1))
        st.table(csv("p2_e8_basket_size").round(1))

# ---------------------------------------------------------------- About the study
with tab_about:
    st.markdown("**What we did**")
    st.write("We built a computer model of a dark store, generated 84 days of orders with morning, evening and late-night "
             "patterns, weekends and rain, and timed every order under six shelf strategies. The model learned from the "
             "first 63 days and was tested on the last 21 days it had never seen.")
    st.markdown("**Model settings**")
    st.table(pd.DataFrame([
        ("Products and shelf spots", "1,200"),
        ("Store", "10 aisles x 30 bays x 4 shelf levels"),
        ("Aisle length / gap", "12.6 m / 1.9 m"),
        ("Walking speed", "1.15 m/s"),
        ("Pickers", "4 (also tested 3, 5, 6)"),
        ("Hours", "5 am to 2 am"),
        ("Target per order", "180 s"),
        ("Time to move one product", "30-60 s"),
    ], columns=["Setting", "Value"]).set_index("Setting"))
    st.caption("Phase 1 settings. Phase 2 uses 6,000 products, 20 aisles x 7 shelves, 3,000 orders a day, 24 hours, "
               "10 pickers and 28 days (21 to learn, 7 to test), all taken from the two store visits. "
               "Every result can be regenerated exactly.")
    with st.expander("Words used on this page"):
        st.markdown("- **Dark store**: a small warehouse closed to the public that only packs app orders.\n"
                    "- **Picker**: the worker who collects items for an order.\n"
                    "- **Best-sellers near the desk (ABC)**: fastest-selling products on the shelves closest to the packing desk.\n"
                    "- **Optimised fixed layout**: the ABC layout fine-tuned by swapping products whenever real orders get shorter walks.\n"
                    "- **Moving stock during the day**: every 2 hours, products predicted to sell next are moved closer to the desk.\n"
                    "- **Perfect forecast**: the model is told exactly what will sell next, the best case possible.")
    st.markdown("**Team**")
    st.write("Raghav Mahawar (1RV23ME086) and Naman Manoj Jain (1RV23EC083)  \n"
             "Mentor: Dr M N Vijaya Kumar, Associate Professor, Dept. of Industrial Engineering and Management  \n"
             "Centre of Excellence for Logistics and Supply Chain Management, RV College of Engineering, Bengaluru")
