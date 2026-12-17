
import csv
import html
import io
import re
import zipfile
from typing import Optional

def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16"):
        try:
            return data.decode(enc)
        except UnicodeError:
            continue
    return data.decode("latin-1", errors="replace")


def read_pdf(data: bytes) -> list[tuple[Optional[int], str]]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ValueError("This PDF is password protected.") from exc

    pages = []

    for i, page in enumerate(reader.pages, start=1):
        txt = clean_text(page.extract_text() or "")
        if txt:
            pages.append((i, txt))

    if sum(len(t) for _, t in pages) < 50:
        raise ValueError(
            "No extractable text found. "
            "This looks like a scanned PDF; run OCR on it first."
        )

    return pages


def read_docx(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        xml = z.read("word/document.xml").decode("utf-8", "ignore")

    paras = []

    for p in re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S):
        p = re.sub(r"<w:tab/>", "\t", p)
        p = re.sub(r"<w:br[^>]*/>", "\n", p)

        t = "".join(
            re.findall(r"<w:t(?: [^>]*)?>(.*?)</w:t>", p, flags=re.S)
        )

        t = html.unescape(t).strip()

        if t:
            paras.append(t)

    return "\n\n".join(paras)


def read_csv(data: bytes) -> str:
    text = _decode(data)

    try:
        rows = list(csv.reader(io.StringIO(text)))

        if not rows:
            return text

        header = [
            h.strip() or f"column {i + 1}"
            for i, h in enumerate(rows[0])
        ]

        lines = []

        for r in rows[1:20001]:
            parts = [
                f"{h}: {v.strip()}"
                for h, v in zip(header, r)
                if v.strip()
            ]

            if parts:
                lines.append("; ".join(parts) + ".")

        return "\n\n".join(lines) or text

    except Exception:
        return text


def extract(name: str, data: bytes) -> list[tuple[Optional[int], str]]:
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else "txt"

    if ext == "pdf":
        return read_pdf(data)

    if ext == "docx":
        text = clean_text(read_docx(data))
    elif ext == "csv":
        text = clean_text(read_csv(data))
    else:
        text = clean_text(_decode(data))

    if len(text) < 20:
        raise ValueError("The file contains almost no readable text.")

    return [(None, text)]
