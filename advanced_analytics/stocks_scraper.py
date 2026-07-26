import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import os


def download_stocks_data(symbols = []):
    if symbols == []:
        symbols = [
        "COMI.CA", "TMGH.CA", "EAST.CA", "ORHD.CA", "ALCN.CA",
        "ETEL.CA", "ABUK.CA", "EGAL.CA", "ORAS.CA", "ORWE.CA",
        "HELI.CA", "BTFH.CA", "PHDC.CA", "VLMRA.CA", "OIH.CA",
        "GBCO.CA", "ARCC.CA", "EGCH.CA", "AMOC.CA", "FWRY.CA",
        "HRHO.CA", "EMFD.CA", "EFID.CA", "JUFO.CA", "MCQE.CA",
        "RMDA.CA", "RAYA.CA", "ISPH.CA", "ADIB.CA", "EFIH.CA"
        ]
    # ===============================
    # Date range: last 1 year
    # ===============================
    end_date = datetime.today()

    start_date = end_date - timedelta(days=365)

    # ===============================
    # Create output folder
    # ===============================
    output_folder = "EGX_Historical_Data"
    os.makedirs(output_folder, exist_ok=True)

    # ===============================
    # Download data for each symbol
    # ===============================
    for symbol in symbols:
        print(f"Downloading {symbol}...")

        data = yf.download(
            symbol,
            period="1y",
            interval="1d",
            auto_adjust=False,
            progress=False
        )


        if data.empty:
            print(f"⚠ No data found for {symbol}")
            continue

        # Reset index to make Date a column
        data.reset_index(inplace=True)

        # Save to CSV
        file_path = os.path.join(output_folder, f"{symbol}.csv")
        data.to_csv(file_path, index=False)

        print(f"Saved → {file_path}")

    print("\n✅ All downloads completed.")

download_stocks_data(['BONY.CA'])