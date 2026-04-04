from playwright.sync_api import sync_playwright
import spacy
from spacy import displacy
import os

print("Loading spacy...")
nlp = spacy.load("en_core_web_sm")
doc = nlp("The patient denies any chest pain or shortness of breath.")

print("Generating displacy HTML...")
html = displacy.render(doc, style="dep", page=True, options={"distance": 110, "bg": "#ffffff", "color": "#000000", "font": "sans-serif"})

html_path = os.path.abspath("assets/temp_negation.html")
with open(html_path, "w", encoding="utf-8") as f:
    f.write(html)

print("Starting playwright...")
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto(f"file:///{html_path}")
    page.wait_for_selector(".displacy")
    element = page.locator(".displacy")
    element.screenshot(path="assets/negation_demo.png")
    browser.close()

print("Screenshot saved to assets/negation_demo.png")
os.remove(html_path)
