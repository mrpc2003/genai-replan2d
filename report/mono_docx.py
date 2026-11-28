"""흑백(모노톤) 과제 보고서 틀. KMU 기본 틀(kmu_docx.KMUReport)의 문서 구조·서체 임베드·수식 변환은 그대로 쓰고
색과 선, 표, 제목 블록, 머리말·꼬리말만 바꾼다.

디자인 규칙(근거: booktabs 문서의 표 규칙, Tufte의 데이터-잉크 원칙, 일반 조판 위계):
  - 색: 글자는 검정(#111), 보조 글자는 회색 두 단계(#3a3a3a, #6b6b6b), 선은 검정 또는 옅은 회색. 채움색 없음.
  - 위계: 크기와 굵기로만 구분한다(제목 17pt ExtraBold > 절 12.5pt Bold > 소절 11pt Bold > 본문 11pt).
  - 표: 세로선과 음영 없이 가로선 세 개(위 굵게, 머리 아래 가늘게, 아래 굵게)와 묶음 머리 아래 가는 선만.
  - 캡션: 왼쪽 정렬, '표 n.'·'그림 n.'만 굵게. 표 캡션은 위, 그림 캡션은 아래.
  - 머리말은 회색 글자와 가는 선 하나, 꼬리말은 회색 쪽번호만.
"""
import re

import kmu_docx as K
from kmu_docx import (KMUReport, Mm, OxmlElement, Pt, RGBColor, WD_ALIGN_PARAGRAPH, WD_TABLE_ALIGNMENT,  # noqa: F401
                      _border, _cell_fmt, _el, _field, _fix_widths, _ins, _mark_size, _no_table_borders, _pfmt,
                      _run, qn)

INK, SUB, MUTE, HAIR = "111111", "3A3A3A", "6B6B6B", "BDBDBD"
# 틀 내부 함수가 읽는 모듈 색 상수를 흑백으로 바꾼다(인라인 코드, 목차 등 남은 곳도 같은 색을 쓰게).
K.NAVY, K.BLUE, K.BLUE_TINT = INK, INK, "F0F0F0"
K.GRAY, K.RULE, K.INK = SUB, HAIR, INK
K.LABEL, K.HEAD_RULE, K.LEADER, K.ROW_ALT = MUTE, HAIR, MUTE, None


def _hyperlink(p, url, text, size, color=SUB):
    """클릭 가능한 외부 링크(밑줄 없음, 회색)."""
    rid = p.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
                           is_external=True)
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), rid)
    r = _run(p, text, size=size, color=color)
    h.append(r._r)
    p._p.append(h)
    return h


class MonoReport(KMUReport):
    def __init__(self, cover, header, *, link=None, header_mm=10, footer_mm=9, para_after=1.5, **kw):
        self.link, self._hdr_mm, self._ftr_mm, self._para_after = link, header_mm, footer_mm, para_after
        super().__init__(cover, header, **kw)

    # ------------------------------------------------------------ 문서 설정
    def _page(self, sec, cover=False):
        super()._page(sec, cover)
        sec.header_distance, sec.footer_distance = Mm(self._hdr_mm), Mm(self._ftr_mm)

    def _styles(self):
        super()._styles()
        st = self.doc.styles
        for name, size, before, after in [("Heading 1", 13.0, 13, 4), ("Heading 2", 11.5, 9, 3)]:
            h = st[name]
            h.font.size, h.font.bold = Pt(size), True
            h.font.color.rgb = RGBColor.from_string(INK)
            pf = h.paragraph_format
            pf.space_before, pf.space_after = Pt(before), Pt(after)
            pf.line_spacing = Pt(size * 1.45)
        st["Caption"].font.color.rgb = RGBColor.from_string(SUB)

    # ------------------------------------------------------------ 머리말·꼬리말
    def _header_footer(self):
        """머리말은 2쪽부터(1쪽은 제목 블록이 대신한다). 쪽번호는 모든 쪽에."""
        sec = self.body_sec
        sec.different_first_page_header_footer = True
        for part in (sec.header, sec.footer, sec.first_page_header, sec.first_page_footer):
            part.is_linked_to_previous = False
        h = sec.header.paragraphs[0]
        h.text = ""
        _pfmt(h, line=11, rule="atLeast", align="L")
        _run(h, self.header_str, size=8.5, color=MUTE)
        _border(h, "bottom", 0.5, HAIR, space_pt=3)
        h1 = sec.first_page_header.paragraphs[0]
        h1.text = ""
        _pfmt(h1, line=11, rule="atLeast", align="L")
        self._secpages_runs = []
        for part in (sec.footer, sec.first_page_footer):
            f = part.paragraphs[0]
            f.text = ""
            _pfmt(f, line=11, rule="atLeast", align="R")
            fmt = dict(size=8.5, color=MUTE)
            _run(f, "[ ", **fmt)
            _field(f, "PAGE", "1", **fmt)
            _run(f, "/", **fmt)
            self._secpages_runs.append(_field(f, "SECTIONPAGES", "1", **fmt))
            _run(f, " ]", **fmt)
        self._secpages_run = self._secpages_runs[0]
        pg = _el("w:pgNumType", start=1)
        pg.set(qn("w:fmt"), "decimal")
        _ins(sec._sectPr, pg)

    def save(self, path, *a, **kw):
        import os
        if os.environ.get("KMU_BODY_PAGES"):
            for r in self._secpages_runs:
                r.text = os.environ["KMU_BODY_PAGES"]
        return super().save(path, *a, **kw)

    # ------------------------------------------------------------ 제목 블록
    def _title_block(self):
        """제목, 부제, 저자 한 줄(오른쪽에 저장소 링크)과 가는 선. 과목 정보는 저자 줄에 합친다."""
        c, d = self.cover_info, self.doc
        p = _pfmt(d.paragraphs[0] if d.paragraphs else d.add_paragraph(), before=0, after=1, line=24, align="L")
        size = 17.0
        while size > 13 and K.text_width_mm(c["title"], K.EMBED[K.SANS_XB]["Regular"], size, -0.01) > self.text_w:
            size -= 0.5
        self.cover_title_pt = size
        _run(p, c["title"], size=size, color=INK, font=K.SANS_XB, spacing=-0.01 * size)
        if c.get("subtitle"):
            p = _pfmt(d.add_paragraph(), before=0, after=7, line=15, align="L")
            _run(p, c["subtitle"], size=11.5, color=SUB, spacing=-0.05)
        p = _pfmt(d.add_paragraph(), before=0, after=10, line=13, align="L")
        _run(p, c["이름"], size=9, bold=True, color=INK)
        _run(p, f"   {c['학과']} {c['학번']}   {c['과목명']}, {c['담당교수']}", size=9, color=SUB)
        if self.link:
            _run(p, "\t", size=9)
            p.paragraph_format.tab_stops.add_tab_stop(Mm(self.text_w), K.WD_TAB_ALIGNMENT.RIGHT)
            _hyperlink(p, self.link, self.link.removeprefix("https://"), 9, color=MUTE)
        _border(p, "bottom", 0.75, INK, space_pt=4)

    # ------------------------------------------------------------ 본문 요소
    def _heading(self, text, level):
        p = super()._heading(text, level)
        ppr = p._p.pPr
        b = ppr.find(qn("w:pBdr")) if ppr is not None else None
        if b is not None:  # 틀의 색 밑줄 제거
            ppr.remove(b)
        return p

    def para(self, text, after=None, **kw):
        """첫 줄 들여쓰기로 문단을 나누므로 문단 뒤 간격은 작게 둔다(들여쓰기와 큰 간격을 함께 쓰지 않는다)."""
        return super().para(text, after=self._para_after if after is None else after, **kw)

    def _runs(self, p, text, size=None, color=None, bold=None):
        """본문과 캡션·주석의 인라인 수식 크기를 둘러싼 글자 크기와 맞춘다."""
        n0 = len(p._p)
        super()._runs(p, text, size, color, bold)
        size = size or self.body_pt
        M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
        for el in list(p._p)[n0:]:
            for mr in el.iter(M + "r"):
                rpr = mr.find(qn("w:rPr"))
                if rpr is None:
                    rpr = OxmlElement("w:rPr")
                    mrpr = mr.find(M + "rPr")
                    (mrpr.addnext if mrpr is not None else (lambda e: mr.insert(0, e)))(rpr)
                for tag in ("w:sz", "w:szCs"):
                    _ins(rpr, _el(tag, val=int(round(size * 2))))
                if color:
                    _ins(rpr, _el("w:color", val=color))

    def runin(self, head, text, **kw):
        """굵은 머리말을 문장 앞에 붙인 문단(소제목 줄을 따로 쓰지 않아 공간을 아낀다)."""
        return self.para(f"**{head}** " + text, **kw)

    def _caption(self, kind, n, caption, before, after, keep_next):
        """caption = (제목, 설명) 또는 제목만. '표 n. 제목.'은 굵은 검정, 설명은 회색(Nature·NeurIPS식 캡션)."""
        title, desc = (caption if isinstance(caption, (tuple, list)) else (caption, ""))
        c = self.doc.add_paragraph(style="Caption")
        _pfmt(c, before=before, after=after, line=9 * 1.55, align="L", keep_next=keep_next)
        _run(c, f"{kind} {n}. ", bold=True, color=INK, spacing=-0.05)
        self._runs(c, title, 9, color=INK, bold=True)
        if desc:
            _run(c, "  ", size=9)
            self._runs(c, desc, 9, color=SUB)
        return c

    def figure(self, path, width_mm, caption, alt=None, before=6, after=8):
        p = self.doc.add_paragraph()
        _pfmt(p, before=before, after=0, align="C", keep_next=True)
        p.paragraph_format.line_spacing = 1.0
        run = p.add_run()
        run.add_picture(path, width=Mm(width_mm))
        dp = run._r.find(".//" + qn("wp:docPr"))
        flat = " ".join(caption) if isinstance(caption, (tuple, list)) else caption
        if dp is not None:
            dp.set("descr", alt or re.sub(r"[*`$]", "", flat))
        self.fig_no += 1
        self._caption("그림", self.fig_no, caption, before=3, after=after, keep_next=False)
        return self.fig_no

    def table(self, header, rows, caption, widths_mm=None, font_pt=9, align=None, note=None, bold_cells=(),
              before=6, after=8, groups=None):
        """booktabs 표. groups=[(라벨, 열 수), ...]면 머리 위에 묶음 머리 행을 두고 묶음마다 가는 선을 긋는다.
        bold_cells: {(데이터 행 번호(0부터), 열)}."""
        self.tab_no += 1
        self._caption("표", self.tab_no, caption, before=before, after=3, keep_next=True)
        ncol, g = len(header), (1 if groups else 0)
        t = self.doc.add_table(rows=g + 1 + len(rows), cols=ncol)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        _no_table_borders(t)
        if widths_mm:
            _fix_widths(t, widths_mm)
        heavy, light, mid = (1.0, INK), (0.5, INK), (0.5, MUTE)
        nil = (0, "auto")
        last = g + len(rows)

        def fmt(cell, bd, text, a_, bold, color=INK, pad_top=None):
            _cell_fmt(cell, borders=bd, margins=(self.cell_pad if pad_top is None else pad_top, 3.5, self.cell_pad, 3.5))
            p = cell.paragraphs[0]
            _pfmt(p, line=font_pt * self.table_line, align=a_, keep_next=True)
            self._runs(p, str(text), font_pt, color=color, bold=bold)
            _mark_size(p, font_pt)

        for i in range(last + 1):
            trpr = t.rows[i]._tr.get_or_add_trPr()
            trpr.append(_el("w:cantSplit"))
            if i <= g:
                trpr.append(_el("w:tblHeader"))
        if groups:
            c0 = 0
            for lab, span in groups:
                cell = t.cell(0, c0).merge(t.cell(0, c0 + span - 1)) if span > 1 else t.cell(0, c0)
                bd = {e: nil for e in ("top", "left", "bottom", "right")}
                bd["top"] = heavy
                if lab:
                    bd["bottom"] = mid
                fmt(cell, bd, lab, "C", True)
                c0 += span
        for j, val in enumerate(header):
            bd = {e: nil for e in ("top", "left", "bottom", "right")}
            bd["bottom"] = light
            if not groups:
                bd["top"] = heavy
            fmt(t.cell(g, j), bd, val, (align[j] if align else ("L" if j == 0 else "C")), True)
        for r, row in enumerate(rows):
            i = g + 1 + r
            if isinstance(row, str):  # 표 폭 전체를 쓰는 묶음 머리 행
                cell = t.cell(i, 0).merge(t.cell(i, ncol - 1)) if ncol > 1 else t.cell(i, 0)
                bd = {e: nil for e in ("top", "left", "bottom", "right")}
                bd["bottom"] = mid
                if i == last:
                    bd["bottom"] = heavy
                fmt(cell, bd, row, "L", True, color=SUB, pad_top=self.cell_pad + (2.0 if r else 0))
                continue
            for j, val in enumerate(row):
                bd = {e: nil for e in ("top", "left", "bottom", "right")}
                if i == last:
                    bd["bottom"] = heavy
                a_ = align[j] if align else ("L" if j == 0 else "C")
                fmt(t.cell(i, j), bd, val, a_, True if (r, j) in bold_cells else None)
        for i in range(last + 1):  # 마지막 행만 다음 문단과 떨어져도 된다
            for c in t.rows[i].cells:
                c.paragraphs[0].paragraph_format.keep_with_next = i < last
        if note:
            q = self.doc.add_paragraph()
            _pfmt(q, before=2.5, after=after, line=8.5 * 1.5, align="J")
            self._runs(q, note, 8.5, color=SUB)
        else:
            _pfmt(self.doc.add_paragraph(), after=0, line=after, rule="exact")
        return self.tab_no

    def references(self, title, items, size=8.5):
        """참고문헌을 한 문단으로 잇는다(쪽 제한 안에서 공간을 아끼려고). 위에 가는 선 하나."""
        p = self.doc.add_paragraph()
        _pfmt(p, before=9, after=0, line=size * 1.55, align="J", keep_lines=True)
        _border(p, "top", 0.5, HAIR, space_pt=4)
        _run(p, title + "  ", size=size, bold=True, color=INK)
        for k, ref in enumerate(items, start=1):
            _run(p, f"[{k}] ", size=size, bold=True, color=SUB)
            self._runs(p, ref + ("  " if k < len(items) else ""), size, color=SUB)
        return p
