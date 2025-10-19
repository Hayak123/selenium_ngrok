import time
import pandas as pd
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from flask import Flask, render_template_string
from pyngrok import ngrok
import matplotlib.pyplot as plt
import io
import base64

# ----------- WEBSITES -----------
websites = [
    "https://www.wikipedia.org",
    "https://www.bbc.com",
    "https://www.cnn.com",
    "https://www.apple.com",
    "https://www.microsoft.com",
    "https://www.amazon.com",
    "https://www.netflix.com",
    "https://www.spotify.com",
    "https://www.nike.com",
    "https://www.adidas.com"
]

# ----------- SCRAPE DATA -----------
def scrape_websites(urls):
    data = []
    options = Options()
    options.add_argument("--headless")  # no browser window
    driver = webdriver.Chrome(options=options)

    for url in urls:
        try:
            start = time.time()
            driver.get(url)
            load_time = round(time.time() - start, 2)

            title = driver.title
            meta_desc = ""
            try:
                meta_desc = driver.find_element("xpath", "//meta[@name='description']").get_attribute("content")
            except:
                pass

            links = driver.find_elements("tag name", "a")
            images = driver.find_elements("tag name", "img")

            data.append({
                "website": url,
                "title_len": len(title),
                "meta_desc_len": len(meta_desc),
                "num_links": len(links),
                "num_images": len(images),
                "load_time": load_time
            })
            print(f"Scraped: {url}")
        except Exception as e:
            print(f"Error scraping {url}: {e}")
    driver.quit()
    return pd.DataFrame(data)

print("Scraping websites...")
df = scrape_websites(websites)
print("\nScraping done!\n", df)

# ----------- FEATURE ENGINEERING & PCA -----------
features = ["title_len", "meta_desc_len", "num_links", "num_images", "load_time"]
X_scaled = StandardScaler().fit_transform(df[features])
pca = PCA(n_components=2)
principalComponents = pca.fit_transform(X_scaled)
df["PCA1"], df["PCA2"] = principalComponents[:,0], principalComponents[:,1]

# ----------- CREATE PCA SCATTERPLOT -----------
plt.figure(figsize=(6,5))
plt.scatter(df["PCA1"], df["PCA2"])
for i, site in enumerate(df["website"]):
    plt.text(df["PCA1"][i]+0.02, df["PCA2"][i], site.split("//")[1].split(".")[0], fontsize=8)
plt.title("PCA of Website Structural Features")
plt.xlabel("PCA1")
plt.ylabel("PCA2")

buf = io.BytesIO()
plt.tight_layout()
plt.savefig(buf, format="png")
buf.seek(0)
plot_data = base64.b64encode(buf.getvalue()).decode("utf-8")

# ----------- FLASK APP -----------
app = Flask(__name__)

HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
  <title>Website PCA Dashboard</title>
  <style>
    body {font-family: Arial; margin:40px; background-color:#fafafa;}
    table {border-collapse: collapse; width: 100%;}
    th, td {border: 1px solid #ddd; padding: 8px;}
    th {background-color: #f2f2f2;}
    h1 {color: #333;}
    img {max-width: 90%; display:block; margin:auto;}
  </style>
</head>
<body>
  <h1>Website Feature Engineering + PCA</h1>
  <h3>Scraped Data</h3>
  {{ table|safe }}
  <h3>PCA Scatter Plot</h3>
  <img src="data:image/png;base64,{{ plot_data }}">
</body>
</html>
"""

@app.route("/")
def home():
    return render_template_string(HTML_PAGE, table=df.to_html(index=False), plot_data=plot_data)

# ----------- DEPLOY WITH NGROK -----------
if __name__ == "__main__":
    public_url = ngrok.connect(5000)
    print("Public URL:", public_url)
    app.run(port=5000)
