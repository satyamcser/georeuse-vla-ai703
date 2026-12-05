"""Add native PowerPoint reveal timings and embed the verified replay."""

from itertools import count
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from lxml import etree

BUILD = Path(__file__).resolve().parent
P = "http://schemas.openxmlformats.org/presentationml/2006/main"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
REL = "http://schemas.openxmlformats.org/package/2006/relationships"
CT = "http://schemas.openxmlformats.org/package/2006/content-types"
P14 = "http://schemas.microsoft.com/office/powerpoint/2010/main"
MEDIA = "historical-query-replay.mp4"


def sub(owner, name, ns=P, **attrs):
    return etree.SubElement(owner, f"{{{ns}}}{name}", **attrs)


def find(owner, name, ns=P):
    return owner.find(f"{{{ns}}}{name}")


def timing_root(slide):
    assert find(slide, "timing") is None
    times = etree.Element(f"{{{P}}}timing")
    ext = find(slide, "extLst")
    if ext is None:
        slide.append(times)
    else:
        slide.insert(slide.index(ext), times)
    par = sub(sub(times, "tnLst"), "par")
    root = sub(par, "cTn", id="1", dur="indefinite", restart="never", nodeType="tmRoot")
    return sub(root, "childTnLst")


def appear_groups(slide, groups):
    shape_ids = {element.get("name"): element.get("id") for element in slide.iter(f"{{{P}}}cNvPr")}
    numbers = count(2)

    def tn(owner, **attrs):
        return sub(owner, "cTn", id=str(next(numbers)), **attrs)

    def start(owner, delay):
        sub(sub(owner, "stCondLst"), "cond", delay=delay)

    sequence = sub(timing_root(slide), "seq", concurrent="1", nextAc="seek")
    main = tn(sequence, dur="indefinite", nodeType="mainSeq")
    steps = sub(main, "childTnLst")
    for group in groups:
        pause = tn(sub(steps, "par"), fill="hold")
        start(pause, "indefinite")
        simultaneous = tn(sub(sub(pause, "childTnLst"), "par"), fill="hold")
        start(simultaneous, "0")
        effects = sub(simultaneous, "childTnLst")
        for index, name in enumerate(group):
            effect = tn(sub(effects, "par"), presetID="1", presetClass="entr", presetSubtype="0",
                        fill="hold", nodeType="clickEffect" if index == 0 else "withEffect")
            start(effect, "0")
            change = sub(sub(effect, "childTnLst"), "set")
            behavior = sub(change, "cBhvr")
            duration = tn(behavior, dur="1", fill="hold")
            start(duration, "0")
            sub(sub(behavior, "tgtEl"), "spTgt", spid=shape_ids[name])
            attr = sub(sub(behavior, "attrNameLst"), "attrName")
            attr.text = "style.visibility"
            sub(sub(change, "to"), "strVal", val="visible")
    for direction in ("prev", "next"):
        conditions = sub(sequence, direction + "CondLst")
        condition = sub(conditions, "cond", evt="on" + direction.capitalize(), delay="0")
        sub(sub(condition, "tgtEl"), "sldTgt")


def embed_video(slide, relationships):
    poster, = slide.iter(f"{{{P}}}pic")
    nonvisual = find(poster, "nvPicPr")
    info = find(nonvisual, "cNvPr")
    info.set("name", "Historical query-frame replay video")
    click = sub(info, "hlinkClick", A, action="ppaction://media")
    click.set(f"{{{R}}}id", "rIdGeoReuseVideo")
    props = find(nonvisual, "nvPr")
    sub(props, "videoFile", A).set(f"{{{R}}}link", "rIdGeoReuseVideo")
    ext = sub(sub(props, "extLst"), "ext", uri="{DAA4B4D4-6D71-4841-9C94-3DE7FCFB9230}")
    sub(ext, "media", P14).set(f"{{{R}}}embed", "rIdGeoReuseEmbedded")
    for ident, kind in (("rIdGeoReuseVideo", R + "/video"),
                        ("rIdGeoReuseEmbedded", "http://schemas.microsoft.com/office/2007/relationships/media")):
        sub(relationships, "Relationship", REL, Id=ident, Type=kind, Target="../media/" + MEDIA)
    node = sub(sub(timing_root(slide), "video"), "cMediaNode", vol="80000")
    duration = sub(node, "cTn", id="2", fill="hold", display="0")
    sub(sub(duration, "stCondLst"), "cond", delay="indefinite")
    sub(sub(node, "tgtEl"), "spTgt", spid=info.get("id"))


groups = {
    3: [["Step1 rule", "Step1 title", "Step1 description"],
        ["Arrow1", "Step2 rule", "Step2 title", "Step2 description"],
        ["Arrow2", "Step3 rule", "Step3 title", "Step3 description", "Fallback band", "Fallback note"]],
    5: [["KVArrow1", "KV2 band", "KV2 title", "KV2 description"],
        ["KVArrow2", "KV3 band", "KV3 title", "KV3 description", "Layer rule"]],
    6: [["Geometry delta"], ["Copy delta", "Shared GPU scope"]],
    7: [["Scaling comparison"], ["Scaling qualification"]],
    8: [["Shadow result"], ["Shadow qualification"]],
    9: [["Demand value", "Demand label"], ["Scenario value", "Scenario label"],
        ["Break-even value", "Break-even label", "Budget band", "Budget context"]],
    10: [["Primary values"], ["Primary qualification"]],
    11: [["Wrist speed"], ["Wrist tradeoff"]],
}

with ZipFile(BUILD / "base.pptx") as source:
    def xml(name):
        return etree.fromstring(source.read(name))

    changed = {}
    for number, steps in groups.items():
        name = f"ppt/slides/slide{number}.xml"
        changed[name] = xml(name)
        appear_groups(changed[name], steps)
    video_slide = "ppt/slides/slide4.xml"
    video_rels = "ppt/slides/_rels/slide4.xml.rels"
    changed[video_slide], changed[video_rels] = xml(video_slide), xml(video_rels)
    embed_video(changed[video_slide], changed[video_rels])
    changed["[Content_Types].xml"] = xml("[Content_Types].xml")
    sub(changed["[Content_Types].xml"], "Default", CT, Extension="mp4", ContentType="video/mp4")
    with ZipFile(BUILD / "animated.pptx", "w", compression=ZIP_DEFLATED) as deck:
        for info in source.infolist():
            if info.filename in changed:
                deck.writestr(info, etree.tostring(changed[info.filename], encoding="UTF-8", xml_declaration=True))
            else:
                deck.writestr(info, source.read(info))
        deck.write(BUILD / MEDIA, "ppt/media/" + MEDIA)
