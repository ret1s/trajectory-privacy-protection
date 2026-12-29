"""Extract the technical material with its original figures, tables and PDF outline."""
from pathlib import Path

from pypdf import PdfReader, PdfWriter


def main():
    here = Path(__file__).resolve().parent
    thesis = PdfReader(here.parents[2] / "reports" / "graduation_thesis.pdf")
    sections = {item.title: thesis.get_destination_page_number(item)
                for item in thesis.outline if not isinstance(item, list)}
    # Use chapter boundaries, independent of front matter and printed page numbers.
    start, stop, references = (sections[name] for name in (
        "Phương pháp đề xuất", "Kết luận", "Tài liệu tham khảo"))
    if not 0 < start < stop < references < len(thesis.pages):
        raise ValueError("Check thesis chapter boundaries")
    pages = [*range(start, stop), *range(references, len(thesis.pages))]
    writer = PdfWriter()
    writer.append(thesis, pages=pages, import_outline=True)
    writer.add_metadata({"/Title": "GeoI-BQ · Review · Phụ lục kỹ thuật",
                         "/Author": "Ngô Minh Hạnh"})
    writer.page_mode = "/UseOutlines"
    writer.write(here / "review_appendix.pdf")


if __name__ == "__main__":
    main()
