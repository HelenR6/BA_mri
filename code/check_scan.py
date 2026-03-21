import os
from collections import defaultdict
import pydicom

root = "/mnt/google_drive/quanta_data/sub-0040/ses-01/mri/REST"

series_files = defaultdict(list)

for fn in os.listdir(root):
    if not fn.lower().endswith(".ima"):
        continue
    path = os.path.join(root, fn)
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
    except Exception as e:
        print("Skip unreadable:", path, e)
        continue

    suid = getattr(ds, "SeriesInstanceUID", None)
    if suid is None:
        # 没有UID就很难分组，但一般都会有
        suid = "NO_SERIES_UID"
    series_files[suid].append(ds)

print(f"Found {len(series_files)} DICOM series (≈ fMRI scans/runs) in {root}\n")

for i, (suid, dss) in enumerate(series_files.items(), 1):
    d0 = dss[0]
    desc = getattr(d0, "SeriesDescription", "NA")
    snum = getattr(d0, "SeriesNumber", "NA")
    # Siemens 有时用 RepetitionTime (0018,0080), 也可能在私有tag里；先读常见的
    tr = getattr(d0, "RepetitionTime", "NA")
    # 时间点数有时在 NumberOfTemporalPositions / ImagesInAcquisition 等字段，不一定都有
    nt = getattr(d0, "NumberOfTemporalPositions", getattr(d0, "ImagesInAcquisition", "NA"))

    print(f"[{i}] SeriesNumber={snum}  Desc={desc}")
    print(f"    SeriesInstanceUID={suid}")
    print(f"    #slices/files={len(dss)}  TR={tr}  NT={nt}\n")
