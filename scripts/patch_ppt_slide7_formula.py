from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PPT = ROOT / "outputs" / "ppt_storyline_20260623" / "ppt+photos.storyline_20260623.pptx"
TMP = PPT.with_suffix(".tmp.pptx")
LEFT_IMG = ROOT / "sample_images" / "sample_01_2024_XY_R2_0N_P001_V10_PL1.png"
RIGHT_IMG = ROOT / "sample_images" / "sample_05_2024_XY_R2_0N_P005_V10_PL1.png"


def emu(inches: float) -> int:
    return int(round(inches * 914400))


def formula_shape_xml(shape_id: int) -> str:
    x, y, cx, cy = emu(5.12), emu(3.36), emu(3.05), emu(1.02)
    return f"""
      <p:sp>
        <p:nvSpPr>
          <p:cNvPr id="{shape_id}" name="NUtE Formula"/>
          <p:cNvSpPr/>
          <p:nvPr/>
        </p:nvSpPr>
        <p:spPr>
          <a:xfrm>
            <a:off x="{x}" y="{y}"/>
            <a:ext cx="{cx}" cy="{cy}"/>
          </a:xfrm>
          <a:prstGeom prst="roundRect"><a:avLst/></a:prstGeom>
          <a:solidFill><a:srgbClr val="FFF8EE"/></a:solidFill>
          <a:ln w="15240">
            <a:solidFill><a:srgbClr val="E1841C"/></a:solidFill>
          </a:ln>
        </p:spPr>
        <p:txBody>
          <a:bodyPr wrap="none" rtlCol="0" anchor="ctr"/>
          <a:lstStyle/>
          <a:p>
            <a:pPr algn="ctr"/>
            <a:r>
              <a:rPr lang="zh-CN" sz="1650" b="1">
                <a:solidFill><a:srgbClr val="B85500"/></a:solidFill>
                <a:latin typeface="Microsoft YaHei"/>
                <a:ea typeface="Microsoft YaHei"/>
              </a:rPr>
              <a:t>NUtE = Yield / TotalN</a:t>
            </a:r>
          </a:p>
          <a:p>
            <a:pPr algn="ctr">
              <a:spcBef><a:spcPts val="500"/></a:spcBef>
            </a:pPr>
            <a:r>
              <a:rPr lang="zh-CN" sz="1080">
                <a:solidFill><a:srgbClr val="60523A"/></a:solidFill>
                <a:latin typeface="Microsoft YaHei"/>
                <a:ea typeface="Microsoft YaHei"/>
              </a:rPr>
              <a:t>氮利用效率 = 产量 / 总吸氮量</a:t>
            </a:r>
          </a:p>
        </p:txBody>
      </p:sp>
    """


def pic_shape_xml(shape_id: int, name: str, rel_id: str, x: float, y: float, w: float, h: float) -> str:
    return f"""
      <p:pic>
        <p:nvPicPr>
          <p:cNvPr id="{shape_id}" name="{name}"/>
          <p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr>
          <p:nvPr/>
        </p:nvPicPr>
        <p:blipFill>
          <a:blip r:embed="{rel_id}"/>
          <a:stretch><a:fillRect/></a:stretch>
        </p:blipFill>
        <p:spPr>
          <a:xfrm>
            <a:off x="{emu(x)}" y="{emu(y)}"/>
            <a:ext cx="{emu(w)}" cy="{emu(h)}"/>
          </a:xfrm>
          <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
        </p:spPr>
      </p:pic>
    """


def patch_slide(xml: str) -> str:
    xml = xml.replace(
        "<a:t>Leaf N：应用诊断线</a:t>",
        "<a:t>Leaf N：叶片氮浓度</a:t>",
    )
    xml = xml.replace(
        "<a:t>更贴近田间快速氮素诊断。适合回答“缺不缺氮、是否需要施肥调整”。</a:t>",
        "<a:t>应用诊断线。更贴近田间快速氮素诊断，适合回答“缺不缺氮、是否需要施肥调整”。</a:t>",
    )

    # Idempotency: remove only shapes inserted by this script if it is rerun.
    xml = re.sub(
        r'\s*<p:sp>(?:(?!</p:sp>).)*?<p:cNvPr id="\d+" name="NUtE Formula"(?:(?!</p:sp>).)*?</p:sp>',
        "",
        xml,
        flags=re.S,
    )
    xml = re.sub(r'\s*<p:pic>.*?<p:cNvPr id="\d+" name="Leaf N Example".*?</p:pic>', "", xml, flags=re.S)
    xml = re.sub(r'\s*<p:pic>.*?<p:cNvPr id="\d+" name="TotalN Example".*?</p:pic>', "", xml, flags=re.S)

    max_id = max(int(x) for x in re.findall(r'<p:cNvPr id="(\d+)"', xml))
    shapes = (
        pic_shape_xml(max_id + 1, "Leaf N Example", "rIdLeafNExample", 1.12, 3.10, 3.02, 1.95)
        + pic_shape_xml(max_id + 2, "TotalN Example", "rIdTotalNExample", 9.23, 3.32, 2.95, 1.80)
        + formula_shape_xml(max_id + 3)
    )
    return xml.replace("</p:spTree>", shapes + "\n    </p:spTree>", 1)


def patch_rels(xml: str) -> str:
    xml = re.sub(r'\s*<Relationship Id="rIdLeafNExample"[^>]*/>', "", xml)
    xml = re.sub(r'\s*<Relationship Id="rIdTotalNExample"[^>]*/>', "", xml)
    rels = (
        '<Relationship Id="rIdLeafNExample" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
        'Target="../media/slide7_leafn_example.png"/>'
        '<Relationship Id="rIdTotalNExample" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
        'Target="../media/slide7_totaln_example.png"/>'
    )
    return xml.replace("</Relationships>", rels + "</Relationships>", 1)


def main() -> None:
    target_slide = None
    with zipfile.ZipFile(PPT, "r") as zin:
        for name in zin.namelist():
            if name.startswith("ppt/slides/slide") and name.endswith(".xml"):
                text = zin.read(name).decode("utf-8")
                if "NUtE 回答科研问题" in text and "Leaf N" in text and "TotalN" in text:
                    target_slide = name
                    break

        if target_slide is None:
            raise RuntimeError("Could not find the target slide for Leaf N / NUtE / TotalN.")
        rels_name = f"ppt/slides/_rels/{Path(target_slide).name}.rels"

        with zipfile.ZipFile(TMP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zout:
            for item in zin.infolist():
                if item.filename in {"ppt/media/slide7_leafn_example.png", "ppt/media/slide7_totaln_example.png"}:
                    continue
                data = zin.read(item.filename)
                if item.filename == target_slide:
                    data = patch_slide(data.decode("utf-8")).encode("utf-8")
                elif item.filename == rels_name:
                    data = patch_rels(data.decode("utf-8")).encode("utf-8")
                zout.writestr(item, data)
            zout.writestr("ppt/media/slide7_leafn_example.png", LEFT_IMG.read_bytes())
            zout.writestr("ppt/media/slide7_totaln_example.png", RIGHT_IMG.read_bytes())

    shutil.move(str(TMP), str(PPT))
    print(f"patched {PPT} ({target_slide})")


if __name__ == "__main__":
    main()
