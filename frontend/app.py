import streamlit as st
import requests

API_URL = "http://backend:8000"


def fetch_items(done_filter=None):
    try:
        params = {}
        if done_filter is not None:
            params["done"] = done_filter
        r = requests.get(f"{API_URL}/items", params=params, timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"Could not reach API: {e}")
        return []


st.set_page_config(page_title="Todo App", page_icon="")
st.title("Todo List")

# --- Sidebar stats ---
with st.sidebar:
    st.header("Stats")
    try:
        stats = requests.get(f"{API_URL}/stats", timeout=5).json()
        st.metric("Total", stats["total"])
        st.metric("Done", stats["done"])
        st.metric("Pending", stats["pending"])
    except Exception:
        st.warning("Could not load stats.")

# --- Add new item ---
st.subheader("Add a new item")
with st.form("add_form", clear_on_submit=True):
    title = st.text_input("Title")
    description = st.text_area("Description", height=80)
    submitted = st.form_submit_button("Add")
    if submitted:
        if not title.strip():
            st.warning("Title cannot be empty.")
        else:
            r = requests.post(
                f"{API_URL}/items",
                json={"title": title, "description": description},
                timeout=5,
            )
            if r.status_code == 201:
                st.success(f"Added: {r.json()['title']}")
            else:
                st.error("Failed to add item.")

st.divider()

# --- List items ---
st.subheader("All Items")
filter_choice = st.radio("Filter", ["All", "Pending", "Done"], horizontal=True)
done_filter = None if filter_choice == "All" else (filter_choice == "Done")
items = fetch_items(done_filter)

if not items:
    st.info("No items yet. Add one above!")
else:
    for item in items:
        col1, col2, col3 = st.columns([5, 2, 1])
        status = "Done" if item["done"] else "Pending"
        col1.markdown(f"**{item['title']}** — {item.get('description', '')}")
        col2.markdown(f"`{status}`")

        if col3.button("Delete", key=f"del_{item['id']}"):
            r = requests.delete(f"{API_URL}/items/{item['id']}", timeout=5)
            if r.status_code == 200:
                st.rerun()

        if not item["done"]:
            if st.button(f"Mark done #{item['id']}", key=f"done_{item['id']}"):
                requests.put(
                    f"{API_URL}/items/{item['id']}",
                    json={"done": True},
                    timeout=5,
                )
                st.rerun()
