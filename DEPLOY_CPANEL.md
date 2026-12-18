# Deploying to cPanel ("Setup Python App")

The API and the demo UI run as **one Python app** on one subdomain:

| URL | What |
|---|---|
| `https://credit.dckennedy.co.za/` | Demo UI |
| `https://credit.dckennedy.co.za/docs` | Interactive API docs |
| `https://credit.dckennedy.co.za/score` | Scoring endpoint |

cPanel runs Python apps with Phusion Passenger (WSGI). `passenger_wsgi.py` adapts the FastAPI (ASGI) app with `a2wsgi`, and the model loads on the first request.

## 1. Build the bundle (on your computer)

```bash
make data train     # only if models/ is empty
make bundle         # -> dist/credit-risk-cpanel.zip (code + model + requirements.txt)
```

## 2. Create the subdomain

cPanel → **Domains** → **Create A New Domain** → `credit.dckennedy.co.za`. Leave the document root as suggested. Untick "Share document root" if that option appears.

## 3. Create the Python app

cPanel → **Setup Python App** → **Create Application**:

| Field | Value |
|---|---|
| Python version | Highest available, **3.12** if offered (3.11 minimum) |
| Application root | `credit-risk-api` |
| Application URL | `credit.dckennedy.co.za` (leave the path empty) |
| Application startup file | `passenger_wsgi.py` |
| Application entry point | `application` |

Click **Create**. cPanel creates the folder `~/credit-risk-api` with a placeholder `passenger_wsgi.py`.

## 4. Upload the code

cPanel → **File Manager** → open `credit-risk-api` → **Upload** `credit-risk-cpanel.zip` → right-click it → **Extract** into the same folder, overwriting the placeholder `passenger_wsgi.py`. Then delete the zip.

The folder should contain `passenger_wsgi.py`, `requirements.txt`, `src/` and `models/`.

## 5. Install the packages

Back in **Setup Python App**, open the app. Under **Configuration files**, type `requirements.txt` → **Add** → **Run Pip Install**. This takes a few minutes; the installed packages need about 300 MB of disk space.

(Alternative, if your plan has **Terminal**: copy the "Enter to the virtual environment" command shown at the top of the app page, run it, then `pip install -r requirements.txt`.)

## 6. Start and check

Click **Restart**. Then open:

- `https://credit.dckennedy.co.za/health` → `{"status":"ok","model_loaded":true}`
- `https://credit.dckennedy.co.za/` → the demo page with a scored example

For HTTPS: cPanel → **SSL/TLS Status** → tick the new subdomain → **Run AutoSSL** (if it isn't issued automatically).

## Updating after a retrain or code change

`make bundle` → upload and extract the new zip over the old files → **Restart** in Setup Python App. Run **Pip Install** again only if `requirements.txt` changed.

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Pip install: "No matching distribution found" for `xgboost-cpu`, `numpy` or `pydantic-core` | The server's Linux is too old for the prebuilt packages, or the Python version is below 3.12. Try the highest Python version; otherwise host the API on Render and keep only the UI on cPanel. |
| Pip install killed / memory error | Plan memory limit. Install from Terminal, or ask Elitehost to raise the limit. |
| `/health` shows `"status":"degraded"` | `models/` is missing or empty in the app folder. Re-extract the bundle. |
| "Incomplete response" or error 500 | Check `~/credit-risk-api/stderr.log` (cPanel writes Passenger errors there). |
| Page loads but scoring fails | Open the browser console; check `/docs` works. |
