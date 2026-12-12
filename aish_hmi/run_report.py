"""Build a portable report from the recorded results of one HMI run."""
import argparse
import base64
from collections import Counter
import csv
from html import escape
import io
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean, stdev
import tempfile

from PIL import Image

from .color_space import CLASS_NAMES, REFERENCE_LAB, RGB
from .models import CHANNELS


REPORT_NAME = "laporan.html"
DECISIONS = ("LAYAK", "TIDAK LAYAK")
STYLE = """
body{margin:0;background:#eef2eb;color:#243620;font:15px system-ui,sans-serif}
main{max-width:1150px;margin:auto;padding:24px}header,section,details{background:white;border:1px solid
#d5dfce;border-radius:9px;padding:18px;margin-bottom:16px}header{border-top:8px solid #496a36}
h1,h2,h3{margin:0 0 12px}h3{font-size:1rem}p{margin:8px 0}a{color:#315d36}nav{margin:16px 0}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px;margin:12px 0}
.cards div{padding:10px;background:#e7efe1}.cards strong{display:block;font-size:1.35rem}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:16px}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;text-align:left}td,th{padding:6px 9px;
border-bottom:1px solid #dce4d7;vertical-align:top}th{background:#e7efe1}td{overflow-wrap:anywhere}
tbody tr:nth-child(even){background:#f7f9f5}summary{cursor:pointer;font-weight:650}
details>div{margin-top:14px}canvas{width:100%;height:auto;background:#f7f9f5}img{max-width:100%;height:auto}
.note{color:#4a5947}pre{white-space:pre-wrap;overflow-wrap:anywhere}
@media print{body{background:white}main{max-width:none;padding:0}nav{display:none}}
"""
CHART = """
for(const plot of document.querySelectorAll('canvas')){
  const data=JSON.parse(plot.nextElementSibling.textContent),ctx=plot.getContext('2d');
  const width=plot.width,height=plot.height,left=58,right=width-18,top=18,bottom=height-34;
  const values=data.map(point=>point[1]).filter(value=>value!==null);
  ctx.font='13px sans-serif';ctx.fillStyle='#40553e';
  if(!values.length){ctx.fillText('Belum ada nilai',left,44);continue;}
  let lo=values.reduce((a,b)=>Math.min(a,b)),hi=values.reduce((a,b)=>Math.max(a,b));
  if(hi===lo){lo-=1;hi+=1;}
  for(let i=0;i<=4;i++){
    const y=top+(bottom-top)*i/4;
    ctx.strokeStyle='#dce4d7';ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(right,y);ctx.stroke();
    ctx.fillText((hi-(hi-lo)*i/4).toFixed(1),6,y+4);
  }
  const first=data[0][0],last=data[data.length-1][0];
  const xFor=seq=>first===last?(left+right)/2:left+(right-left)*(seq-first)/(last-first);
  ctx.fillText('Siklus '+first,left,height-10);
  if(last!==first){ctx.textAlign='right';ctx.fillText(String(last),right,height-10);ctx.textAlign='left';}
  ctx.strokeStyle=ctx.fillStyle='#496a36';ctx.lineWidth=2;ctx.beginPath();let connected=false;
  for(const [seq,value] of data){
    if(value===null){connected=false;continue;}
    const x=xFor(seq),y=bottom-(bottom-top)*(value-lo)/(hi-lo);
    if(connected){ctx.lineTo(x,y);}else{ctx.moveTo(x-1,y);ctx.lineTo(x+1,y);}
    connected=true;
  }
  ctx.stroke();
}
"""


def cell(value):
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return escape(str(value))


def number(value):
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def rows(folder):
    with (folder / "results.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row.get("sequence") or "").isdigit() and row.get("status"):
                yield row


def table(stream, headings, records):
    stream.write('<div class="scroll"><table><thead><tr>')
    stream.write("".join(f"<th>{cell(title)}</th>" for title in headings))
    stream.write("</tr></thead><tbody>")
    for record in records:
        stream.write("<tr>" + "".join(f"<td>{cell(value)}</td>" for value in record) + "</tr>")
    stream.write("</tbody></table></div>")


def statistics(points):
    values = [value for _, value in points if value is not None]
    if not values:
        return 0, None, None, None, None
    return len(values), fmean(values), stdev(values) if len(values) > 1 else None, min(values), max(values)


def write_summary(stream, folder, metadata):
    statuses, decisions, labels = Counter(), Counter(), Counter()
    ethanol, scores = [], []
    lab = {feature: [] for feature in REFERENCE_LAB}
    saved = 0
    for row, record in snapshot_rows(folder):
        sequence = int(row["sequence"])
        statuses[row["status"]] += 1
        saved += bool(row.get("sample_id"))
        if row.get("qc_decision") in DECISIONS:
            decisions[row["qc_decision"]] += 1
        if row.get("color_label"):
            labels[row["color_label"]] += 1
        ethanol.append((sequence, number(row.get("ethanol_percent"))))
        score = number(row.get("color_score"))
        scores.append((sequence, None if score is None else score * 100))
        if record and (record.get("image_quality") or {}).get("valid"):
            features = record.get("features") or {}
            for feature, values in lab.items():
                values.append((sequence, number(features.get(feature))))

    settings = metadata["settings"]
    planned = settings["count"] or "Terus-menerus"
    mode = "Multimodal" if settings["multimodal"] else "Warna"
    attempted = sum(statuses.values())
    stream.write(f'<header><h1>Laporan Pengukuran {mode}</h1><p>{cell(metadata["run_id"])}</p>')
    cards = [("Siklus tercatat", attempted), ("Sampel tersimpan", saved)]
    if settings["multimodal"]:
        cards += [("Layak", decisions["LAYAK"]), ("Tidak Layak", decisions["TIDAK LAYAK"]),
                  ("Tanpa keputusan QC", attempted - sum(decisions.values()))]
    stream.write('<div class="cards">' + "".join(f"<div><strong>{value}</strong>{label}</div>" for label, value in cards)
                 + "</div></header><nav><a href='#analisis'>Analisis</a> · <a href='#siklus'>Hasil per siklus</a></nav>")
    stream.write('<section><h2>Pengaturan Run</h2>')
    settings_rows = [
        ("Status", metadata.get("status")), ("Mulai (UTC)", metadata.get("started_at")),
        ("Selesai (UTC)", metadata.get("finished_at")), ("Target siklus", planned),
        ("Jeda awal (detik)", settings.get("initial_delay")), ("Interval (detik)", settings.get("interval")),
        ("ROI konfigurasi (piksel)", metadata.get("roi_size")),
        ("Batas usia pasangan (detik)", metadata.get("max_measurement_age_seconds")),
    ]
    if metadata.get("error"):
        settings_rows.append(("Gangguan run", metadata["error"]))
    if settings["multimodal"]:
        criteria = metadata.get("criteria") or {}
        settings_rows.extend((
            ("Kriteria QC", criteria.get("version")),
            ("Kelas warna diterima", ", ".join(CLASS_NAMES.get(key, str(key))
                                               for key in criteria.get("accepted_color_classes", []))),
            ("Batas etanol (%)", f"{criteria['ethanol_operator']} {criteria['ethanol_threshold']:g}" if criteria else None),
            ("Skor warna minimum (0–1)", criteria.get("minimum_color_confidence")),
        ))
    table(stream, ("Pengaturan", "Nilai"), settings_rows)
    stream.write('</section><section id="analisis"><h2>Analisis Run</h2>')
    if settings["multimodal"]:
        decided = sum(decisions.values())
        rate = f'{decisions["LAYAK"] / decided:.1%} dari {decided} keputusan' if decided else "—"
        stream.write(f"<p><strong>Proporsi Layak</strong> {rate}</p>")
    metrics = [("Skor kelas terpilih (%)", scores)]
    if settings["multimodal"]:
        metrics.insert(0, ("Estimasi etanol (%)", ethanol))
    color_metrics = [(label, lab[feature]) for label, feature in zip(("L*", "a*", "b*"), REFERENCE_LAB)]
    table(stream, ("Metrik", "N", "Rata-rata", "SD sampel", "Minimum", "Maksimum"),
          ((name, *statistics(series)) for name, series in metrics + color_metrics))
    stream.write('<div class="grid">')
    for name, series in metrics:
        stream.write(f'<div><h3>{name}</h3><canvas width="720" height="200" role="img" aria-label="{name}">'
                     f'</canvas><script type="application/json">{json.dumps(series, allow_nan=False)}</script></div>')
    stream.write('</div><div class="grid">')
    table(stream, ("Status siklus", "Jumlah"), statuses.most_common())
    table(stream, ("Kelas warna", "Jumlah"), labels.most_common())
    stream.write('</div><p class="note">Statistik memakai nilai yang tersedia. Skor ANN adalah skor prediksi. '
                 'Akurasi warna dan QC serta galat estimasi etanol memerlukan referensi independen.</p></section>')


def snapshot_rows(folder):
    """Match CSV rows to their original records by sequence and sample identity."""
    path = folder / "observations.jsonl"
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            snapshots = (json.loads(line) for line in stream if line.endswith("\n"))
            saved = next(snapshots, None)
            for row in rows(folder):
                sequence = int(row["sequence"])
                while saved and saved["sequence"] < sequence:
                    saved = next(snapshots, None)
                record = saved["sample"] if saved and saved["sequence"] == sequence else None
                yield row, record if same_sample(folder, row, record) else None
        return
    for row in rows(folder):
        sample_id = row.get("sample_id") or ""
        record = None
        if re.fullmatch(r"S\d+", sample_id):
            path = folder.parent.parent / "data" / "samples" / f"{sample_id}.json"
            if path.is_file():
                candidate = json.loads(path.read_text(encoding="utf-8"))
                if same_sample(folder, row, candidate):
                    record = candidate
        yield row, record


def same_sample(folder, row, record):
    return record and (record.get("sample_id"), record.get("measurement_cycle"), record.get("run_id"),
                       record.get("run_sequence")) == (row.get("sample_id"), row.get("measurement_cycle"),
                                                        folder.name, int(row["sequence"]))


def thumbnail(folder, record):
    sample_id = record["sample_id"]
    if not re.fullmatch(r"S\d+", sample_id):
        return ""
    try:
        with Image.open(folder.parent.parent / "captures" / f"{sample_id}.png") as original:
            roi = record.get("roi")
            image = (original.crop(roi) if roi else original).convert("RGB")
            image.thumbnail((192, 192))
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=78)
    except OSError:
        return ""
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f'<img loading="lazy" alt="Cuplikan ROI {sample_id}" src="data:image/jpeg;base64,{encoded}">'


def write_cycles(stream, folder):
    fields = (("sequence", "Siklus"), ("sample_id", "Sampel"), ("camera_at", "Kamera (UTC)"),
              ("color_label", "Warna"), ("color_score", "Skor ANN (0–1)"), ("ethanol_percent", "Etanol (%)"),
              ("qc_decision", "Keputusan QC"), ("status", "Status"), ("error", "Keterangan"))
    stream.write('<section id="siklus"><h2>Hasil per Siklus</h2>')
    table(stream, (title for _, title in fields),
          ((row.get(field) for field, _ in fields) for row in rows(folder)))
    stream.write('</section><section><h2>Rincian Pengukuran</h2>')
    for row, record in snapshot_rows(folder):
        stream.write(f'<details><summary>Siklus {cell(row["sequence"])} · {cell(row["sample_id"])}</summary><div>')
        table(stream, ("Rekam jejak", "Nilai"), ((title, row.get(field)) for field, title in (
            ("attempted_at", "Percobaan (UTC)"), ("measurement_cycle", "ID pasangan"),
            ("camera_at", "Kamera (UTC)"), ("sensor_at", "Sensor (UTC)"), ("image", "Frame asli (relatif terhadap state)"),
            ("color_model", "Versi ANN"), ("ethanol_model", "Versi PLSR"), ("criteria_version", "Versi kriteria QC"),
            ("qc_status", "Status QC"), ("qc_decision", "Keputusan QC"), ("error", "Keterangan"))))
        if record:
            write_record(stream, folder, record)
        elif row.get("sample_id"):
            stream.write('<p>Rekaman lengkap untuk sampel ini tidak tersedia.</p>')
        stream.write('</div></details>')
    stream.write('</section>')


def write_record(stream, folder, record):
    stream.write(thumbnail(folder, record))
    features = record.get("features") or {}
    color = record.get("color") or {}
    qc = record.get("qc") or {}
    reading = record.get("reading") or {}
    ethanol = record.get("ethanol") or {}
    stream.write('<div class="grid"><div>')
    parameters = [(name, features.get(key)) for name, key in zip(("R", "G", "B", "L*", "a*", "b*"),
                                                                 (*RGB, *REFERENCE_LAB))]
    parameters.extend((
        ("Kotak ROI (x1, y1, x2, y2)", record.get("roi")), ("Status warna", qc.get("color_status")),
        ("Status etanol", qc.get("ethanol_status")), ("Versi sumber sensor", reading.get("source_version")),
        ("Satuan sensor", reading.get("units")), ("Kualitas sensor", reading.get("quality")),
    ))
    table(stream, ("Parameter", "Nilai"), parameters)
    if color:
        weights = color.get("weights") or {}
        total = sum(weights.values())
        classes = tuple(CLASS_NAMES.values())
        scores = [("Terpilih", color["selected"]), *color.get("members", {}).items()]
        stream.write('<h3>Prediksi ANN</h3>')
        table(stream, ("Model / anggota", "Label", "Bobot aktual", *classes),
              ((key, score.get("label"), weights.get(key, 0) / total if total and key != "Terpilih" else None,
                *(score.get("probabilities", {}).get(label) for label in classes)) for key, score in scores))
        stream.write(f'<p>Mode ANN {cell(color.get("mode"))} · Anggota {cell(color.get("member"))}</p>')
    stream.write('</div><div>')
    if reading:
        signals = dict(zip(CHANNELS, ethanol.get("calibrated_features") or []))
        table(stream, ("Panjang gelombang (nm)", "Intensitas tercatat", "Masukan PLSR"),
              ((key[1:], (reading.get("features") or {}).get(key), signals.get(key)) for key in CHANNELS))
    stream.write('</div></div><details><summary>Rekaman lengkap (JSON)</summary>')
    stream.write(f'<pre>{escape(json.dumps(record, ensure_ascii=False, indent=2))}</pre></details>')


def build_report(folder, metadata=None):
    folder = Path(folder)
    if metadata is None:
        metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=folder, mode="w", encoding="utf-8", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write('<!doctype html><html lang="id"><head><meta charset="utf-8">'
                         '<meta name="viewport" content="width=device-width, initial-scale=1">'
                         f'<title>Laporan AISH · {cell(metadata["run_id"])}</title><style>{STYLE}</style></head><body><main>')
            write_summary(stream, folder, metadata)
            write_cycles(stream, folder)
            stream.write(f'</main><script>{CHART}</script></body></html>')
        output = folder / REPORT_NAME
        os.replace(temporary, output)
        return output
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Run directory that contains results.csv and metadata.json")
    args = parser.parse_args()
    print(build_report(args.folder))


if __name__ == "__main__":
    main()
