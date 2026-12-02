# FluSight submission guide: AAdeoye-GBQR (designated) and AAdeoye-GrowthModels

Everything here can be done in a web browser on GitHub except running the forecast, which needs Python on your computer.

## One-time setup (Wednesday morning, December 2)

### A. Put your code on GitHub
1. Sign in to GitHub as **Hachievers**.
2. Click **+ → New repository**.
   - Name: `flusight-growthmodels`
   - Visibility: **Public**
   - Do not add a README.
   - Click **Create repository**.
3. Unzip `flusight-growthmodels-v1.1.zip` on your computer.
4. On the new repository page, click **uploading an existing file**.
   - Drag in everything **inside** the `flusight-growthmodels` folder.
   - Leave out the `dry-run` folder.
5. Commit message: `Initial release v1.1`. Click **Commit changes**.

### B. Register your model with the hub (metadata pull request)
1. Go to https://github.com/cdcepi/FluSight-forecast-hub and click **Fork**, then **Create fork**.
2. In **your** fork, open the `model-metadata` folder and click **Add file → Upload files**.
3. Upload **both** metadata files from the repo's `model-metadata` folder: `AAdeoye-GBQR.yml` and `AAdeoye-GrowthModels.yml`.
4. Do not change their contents.
5. Choose **Create a new branch for this commit and start a pull request**. Branch name: `aadeoye-metadata`. Click **Propose changes**.
6. Make sure the pull request goes **from** `Hachievers/FluSight-forecast-hub` **to** `cdcepi/FluSight-forecast-hub` `main`.
   - Title: `Add AAdeoye-GBQR and AAdeoye-GrowthModels model metadata`
   - Click **Create pull request**.
7. Wait a few minutes for the automatic checks. A green check means it passed. If they fail, screenshot the error and send it to me.

## Every Wednesday (first one: December 2, reference date December 5)

1. **Get the latest data.** From the hub, download these three files into your repo folder, using **Download raw file** on each:
   - `target-data/target-hospital-admissions.csv`
   - `target-data/target-ed-visits-prop.csv`
   - `auxiliary-data/locations.csv` (download once)

   The hub updates the first two on Wednesdays. Check that the newest date is the previous Saturday. For December 2, that is November 28, 2026.
2. **Run both models.** GBQR takes about 20 seconds; GrowthModels about 4 minutes.
   ```
   pip install numpy scipy pandas lightgbm
   python run_gbqr.py --hosp target-hospital-admissions.csv --ed target-ed-visits-prop.csv --locations locations.csv --reference-date 2026-12-05
   python run_forecast.py --target-data target-hospital-admissions.csv --reference-date 2026-12-05
   ```
   The reference date is the **Saturday after** the Wednesday deadline.
3. **Check both files.** Each should print `OK`. Download `hub-config/tasks.json` once.
   ```
   python validate_submission.py model-output/AAdeoye-GBQR/2026-12-05-AAdeoye-GBQR.csv tasks.json
   python validate_submission.py model-output/AAdeoye-GrowthModels/2026-12-05-AAdeoye-GrowthModels.csv tasks.json
   ```
4. **Submit.** In your fork, click **Sync fork**, then upload each CSV into its own folder:
   - `model-output/AAdeoye-GBQR/`
   - `model-output/AAdeoye-GrowthModels/`

   Upload only the two CSV files, nothing else. Open one pull request to `cdcepi/FluSight-forecast-hub` `main` titled `AAdeoye 2026-12-05`.
5. **Deadline: 11 PM Eastern every Wednesday.** Aim for 6 PM.
6. **Keep a record for the RFE.**
   - Save a PDF or screenshot of each merged pull request showing the date and the green checks.
   - Commit the same CSVs to your own repo's `model-output/` folder.

If the forecast pull request fails because the metadata isn't merged yet, add the forecast files to the metadata pull request's branch so everything arrives together.

## Reference dates through shipping

| Wednesday deadline | Reference date (Saturday) |
|---|---|
| Dec 2 | 2026-12-05 |
| Dec 9 | 2026-12-12 |
| Dec 16 | 2026-12-19 |
| Dec 23 | 2026-12-26 |
| Dec 30 | 2027-01-02 |
| Jan 6 | 2027-01-09 |

Keep submitting after the RFE is mailed. Steady participation through May 26, 2027 is what makes it credible.

## How to describe this in the RFE (exact wording)

"Since December 2, 2026, I have submitted weekly forecasts of influenza hospital admissions to the CDC FluSight forecasting hub as an independent team (models AAdeoye-GBQR and AAdeoye-GrowthModels)."

Do not say:
- CDC "used," "adopted," or "selected" the model
- the model is "part of the CDC ensemble" (unless the hub's own records show it)
- the model "outperforms" CDC's ensemble. Only the retrospective 2025–26 evaluation showed that, and it did not hold in 2024–25. Report both seasons, or neither.
