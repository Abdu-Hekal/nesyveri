"""
CAVIAR dataset parsing utilities (from nesya/caviar).
Parses XML annotations and builds video sequences with object bounding boxes.
"""

import math
import os
from pathlib import Path
from xml.etree import ElementTree


def _children(node) -> list:
    return list(node)


def parse_caviar_dataset(root_dir: str | Path, minimum_frames: int = 20) -> dict:
    """
    Parse CAVIAR XML annotations into video sequences.
    Returns dict mapping "key:group_id" -> {xml_file, history, video_file, frame_range}
    """
    root_dir = Path(root_dir)
    xml_files = [f for f in os.listdir(root_dir) if f.endswith(".xml")]
    complex_event_data = {}

    for current_file in xml_files:
        xml_path = root_dir / current_file
        root = ElementTree.parse(xml_path).getroot()
        video_file = root.attrib["name"] + ".mpg"
        frames = _children(root)

        parsed_frames = []
        group_info = {}

        for i, frame in enumerate(frames):
            objectlist, grouplist = _children(frame)
            frame_objects = {}
            for obj in _children(objectlist):
                orientation, box, *_, hypothesislist = _children(obj)
                orientation = int(orientation.text)
                box_h = int(box.attrib["h"])
                box_w = int(box.attrib["w"])
                box_xc = int(box.attrib["xc"])
                box_yc = int(box.attrib["yc"])
                simple_event = _children(_children(hypothesislist)[0])[0].text
                frame_objects[int(obj.attrib["id"])] = {
                    "orientation": orientation,
                    "box_height": box_h,
                    "box_width": box_w,
                    "box_xcenter": box_xc,
                    "box_ycenter": box_yc,
                    "simple_event": simple_event,
                }

            frame_groups = {}
            for group in _children(grouplist):
                orientation, box, members, _, hypothesislist = _children(group)
                members = tuple(map(int, members.text.split(",")))
                complex_event = _children(_children(hypothesislist)[0])[-1].text
                if int(group.attrib["id"]) not in group_info:
                    group_info[int(group.attrib["id"])] = {"members": members, "start_frame": i}
                frame_groups[int(group.attrib["id"])] = {
                    "orientation": int(orientation.text),
                    "box_height": int(box.attrib["h"]),
                    "box_width": int(box.attrib["w"]),
                    "box_xcenter": int(box.attrib["xc"]),
                    "box_ycenter": int(box.attrib["yc"]),
                    "members": members,
                    "complex_event": complex_event,
                }

            parsed_frames.append({"objects": frame_objects, "groups": frame_groups})

        for group_id, info in group_info.items():
            start = info["start_frame"]
            while start > 0:
                if all(m in parsed_frames[start]["objects"] for m in info["members"]):
                    start -= 1
                else:
                    break
            start += 1

            end = info["start_frame"]
            while end < len(parsed_frames):
                if all(m in parsed_frames[end]["objects"] for m in info["members"]):
                    end += 1
                else:
                    break

            history = []
            for i in range(start, end):
                frame = parsed_frames[i]
                frame_objects = [
                    obj for oid, obj in frame["objects"].items()
                    if oid in info["members"]
                ]
                if len(frame_objects) != 2:
                    continue
                left, right = frame_objects
                distance = math.dist(
                    (left["box_xcenter"], left["box_ycenter"]),
                    (right["box_xcenter"], right["box_ycenter"]),
                )
                complex_event = (
                    frame["groups"][group_id]["complex_event"]
                    if group_id in frame["groups"]
                    else "no_event"
                )
                history.append({
                    "frame_id": i,
                    "objects": [
                        {
                            **left,
                            "box_xcenter": left["box_xcenter"],
                            "box_ycenter": left["box_ycenter"],
                            "box_width": left["box_width"],
                            "box_height": left["box_height"],
                        },
                        {
                            **right,
                            "box_xcenter": right["box_xcenter"],
                            "box_ycenter": right["box_ycenter"],
                            "box_width": right["box_width"],
                            "box_height": right["box_height"],
                        },
                    ],
                    "distance": distance,
                    "complex_event": complex_event,
                })

            if len(history) > minimum_frames:
                key = f"{current_file.removesuffix('.xml')}:{group_id}"
                complex_event_data[key] = {
                    "xml_file": str(xml_path),
                    "history": history,
                    "video_file": video_file,
                    "frame_range": (start, end),
                }

    return complex_event_data
