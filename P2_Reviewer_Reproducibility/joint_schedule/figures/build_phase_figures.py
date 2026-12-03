"""Generate self-contained TikZ figures from the measured-phase replay archive."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path


COLORS = {
    "ink": "213247", "muted": "495C70", "axis": "6C7C8D", "grid": "E0E7ED",
    "blue": "2C5083", "amber": "A94F12", "teal": "007A73", "limit": "594666",
    "fill": "E5F3F0", "rest": "F2F4F7", "point": "A0ACB9", "alert": "F8F0F1",
}
CHOICES = {
    "thermal": ("blue", "circle", "dash pattern=on 1bp off 1.85bp", "Thermal limit"),
    "hard": ("teal", "square", "solid", "Hard rainflow"),
    "soft": ("amber", "triangle", "dash pattern=on 4.4bp off 2.35bp", "Soft rainflow"),
}


def color(name):
    return f"phase{name}"


def xy(x, y):
    return f"({x:.3f},{y:.3f})"


class Graphic:
    def __init__(self, height, placement="!htbp"):
        self.lines = [
            rf"\begin{{figure}}[{placement}]", r"\centering", r"\resizebox{\linewidth}{!}{%",
            r"\begin{tikzpicture}[x=1bp,y=1bp,line cap=round,line join=round]",
        ]
        self.lines.extend(rf"\definecolor{{{color(name)}}}{{HTML}}{{{value}}}" for name, value in COLORS.items())
        self.lines.append(rf"\path[use as bounding box] (0,0) rectangle (455,{height});")

    def add(self, command):
        self.lines.append(command)

    def line(self, points, stroke="axis", width=.65, style="solid"):
        path = " --\n".join(xy(*p) for p in points)
        self.add(rf"\draw[draw={color(stroke)},line width={width}bp,{style}] {path};")

    def area(self, p, q, fill):
        self.add(rf"\path[fill={color(fill)}] {xy(*p)} rectangle {xy(*q)};")

    def label(self, x, y, text, anchor="center", size=8.3, stroke="muted", bold=False, rotate=0):
        font = rf"\sffamily\fontsize{{{size}}}{{{size+1.5:g}}}\selectfont"
        if bold:
            font += r"\bfseries"
        self.add(rf"\node[anchor={anchor},inner sep=0pt,rotate={rotate},text={color(stroke)},font={{{font}}}] at {xy(x,y)} {{{text}}};")

    def marker(self, x, y, shape, stroke, size=3, fill="white", width=.9):
        fill_color = color(fill) if fill in COLORS else fill
        opt = f"draw={color(stroke)},fill={fill_color},line width={width}bp"
        if shape == "circle":
            path = rf"{xy(x,y)} circle[radius={size}bp]"
        elif shape == "square":
            path = f"{xy(x-size,y-size)} rectangle {xy(x+size,y+size)}"
        elif shape == "triangle":
            path = f"{xy(x,y+1.25*size)} -- {xy(x-size,y-.7*size)} -- {xy(x+size,y-.7*size)} -- cycle"
        elif shape == "cross":
            self.line([(x-size,y-size), (x+size,y+size)], stroke, width)
            self.line([(x-size,y+size), (x+size,y-size)], stroke, width)
            return
        else:
            raise ValueError(shape)
        self.add(rf"\path[{opt}] {path};")

    def key(self, y, start=53, lines=False):
        for x, (stroke, shape, style, title) in zip((start,start+123,start+247), CHOICES.values(), strict=True):
            if lines:
                self.line([(x-9,y), (x+9,y)], stroke, 1.15, style)
            self.marker(x,y,shape,stroke,2.6)
            self.label(x+14,y,title,anchor="west",size=8.8,stroke="ink")

    def finish(self, label, caption):
        self.lines.extend([
            r"\end{tikzpicture}%", "}", rf"\caption{{{caption}}}",
            rf"\label{{{label}}}", r"\end{figure}", "",
        ])
        return "\n".join(self.lines)


@dataclass
class Axis:
    g: Graphic
    x0: float
    x1: float
    y0: float
    y1: float
    xlim: tuple
    ylim: tuple

    def p(self, x, y):
        xr = (x-self.xlim[0])/(self.xlim[1]-self.xlim[0])
        yr = (y-self.ylim[0])/(self.ylim[1]-self.ylim[0])
        return self.x0 + xr*(self.x1-self.x0), self.y0 + yr*(self.y1-self.y0)

    def area(self, xlo, ylo, xhi, yhi, fill):
        self.g.area(self.p(xlo,ylo),self.p(xhi,yhi),fill)

    def hline(self, y, stroke="grid", width=.45, style="solid"):
        self.g.line([self.p(self.xlim[0], y),self.p(self.xlim[1], y)], stroke, width, style)

    def vline(self, x, stroke="grid", width=.45, style="solid"):
        self.g.line([self.p(x,self.ylim[0]),self.p(x,self.ylim[1])], stroke, width, style)

    def start_clip(self):
        self.g.add(r"\begin{scope}")
        self.g.add(rf"\clip {xy(self.x0,self.y0)} rectangle {xy(self.x1,self.y1)};")

    def stop_clip(self):
        self.g.add(r"\end{scope}")

    def axes(self, xticks, yticks, xlabel="", ylabel="", xfmt="g", right=False):
        for tick in yticks:
            self.hline(tick)
            _, dy = self.p(self.xlim[0],tick)
            edge = self.x1 if right else self.x0
            sign = 1 if right else -1
            self.g.line([(edge,dy), (edge+3*sign,dy)])
            self.g.label(edge+6*sign,dy,f"{tick:g}","west" if right else "east")
        for tick in xticks:
            dx, _ = self.p(tick,self.ylim[0])
            self.g.line([(dx,self.y0),(dx,self.y0-3)])
            self.g.label(dx,self.y0-7,format(tick,xfmt),"north")
        side = self.x1 if right else self.x0
        self.g.line([(self.x0,self.y0), (self.x1,self.y0)])
        self.g.line([(side,self.y0), (side,self.y1)])
        if xlabel:
            self.g.label((self.x0+self.x1)/2,self.y0-23,xlabel,size=8.9,stroke="ink")
        if ylabel:
            self.g.label(self.x0-34,(self.y0+self.y1)/2,ylabel,size=8.9,stroke="ink",rotate=90)

    def title(self, text, offset=13):
        self.g.label(self.x0,self.y1+offset,text,"west",10.15,"ink",bold=True)


def scatter(report):
    g = Graphic(240)
    g.key(229)
    overview = Axis(g, 50, 224, 58, 194, (35.52,38.21), (125,194))
    detail = Axis(g, 277, 438, 58, 194, (35.945,36.047), (153.8,165.4))
    budget = report["budget"]
    primary, strict = report["rms_limit_A"], report["strict_limit_A"]
    chosen = {row["action_sha256"]: CHOICES[key][:2] for key, row in report["primary"]["picks"].items()}
    work = report["work_reference_J"]

    for axis, xticks, yticks, ylabel, fmt in (
        (overview, [35.6,36.4,37.2,38], [130,150,170,190], "Maximum terminal rainflow", ".1f"),
        (detail, [35.95,35.98,36.01,36.04], [154,156,158,160,162,164], "", ".2f"),
    ):
        axis.area(axis.xlim[0],axis.ylim[0],primary,budget,"fill")
        axis.axes(xticks,yticks,"Traction RMS error (A)",ylabel,xfmt=fmt,right=(axis is detail))
        axis.hline(budget,"limit",.85,"dash pattern=on 4bp off 2.5bp")
        axis.vline(primary,"axis",.75,"dash pattern=on 1.1bp off 1.7bp")
        if axis is detail:
            axis.vline(strict,"axis",.75,"dash pattern=on 1.1bp off 1.7bp")
        for row in report["catalogue"]:
            fingerprint = row["action_sha256"]
            if fingerprint in chosen:
                continue
            x, y = row["traction_RMS_A"], row["RF_max"]
            if not (axis.xlim[0] <= x <= axis.xlim[1] and axis.ylim[0] <= y <= axis.ylim[1]):
                continue
            work_pass = abs(row["traction_work_J"]-work) <= report["work_relative"]*abs(work)
            original = row["stage"] == "original"
            shape = "circle" if work_pass else "cross"
            fill = "white" if original else "point"
            stroke = "axis" if original else "point"
            if row["service_matched"] and y <= budget:
                shape, fill, stroke = "circle", "white", "teal"
            g.marker(*axis.p(x,y),shape,stroke,2.05 if original else 1.5,fill,.68)
        for row in report["primary"]["picks"].values():
            x, y = row["traction_RMS_A"], row["RF_max"]
            if axis.xlim[0] <= x <= axis.xlim[1] and axis.ylim[0] <= y <= axis.ylim[1]:
                stroke, shape = chosen[row["action_sha256"]]
                g.marker(*axis.p(x,y), shape, stroke, 3.35, width=1.05)

    overview.title("(a) All 86 candidates")
    detail.title("(b) Close-up at the service boundary")
    xx, yy = overview.p(37.43,budget)
    g.label(xx, yy+5, "Budget", "south west", 8, "limit")
    for cap, text, anchor, dx in ((strict,r"$0.5\%$","south east",-4),
                                  (primary,r"$0.5\%+0.05$ A","south west",4)):
        x, y = detail.p(cap,detail.ylim[1])
        g.label(x+dx,y+1.5,text,anchor,7.9,"ink")
    for x, shape, fill, title in ((56,"circle","white","Original"),(151,"circle","point","Added"),
                                   (249,"cross","white","Outside work band")):
        g.marker(x,14,shape,"axis" if fill=="white" else "point",2.2,fill,.72)
        g.label(x+8,14,title,"west",8.3,"ink")
    g.area((373,10),(382,18),"fill")
    g.label(387,14,"Joint limits$^{*}$","west",8.3,"ink")
    caption = (
        "Candidate schedules on the measured-phase-current replay. Each point is a complete simulated schedule. "
        "The shaded region marks where the primary current limit and the rainflow budget are both met. "
        "The signed work check also applies ($^{*}$). The close-up shows the pure current limit and the "
        r"primary limit with the 0.05~A term. The three points within the shaded region there pass the work check. "
        "The open teal circle marks the third budget-feasible schedule. None of the points to the left of the pure limit meets the rainflow budget."
    )
    return g.finish("fig:phase-service-map",caption)


def series(points, kind):
    kept = [points[0]]
    for point in points[1:]:
        if kind == "step" and point[1] == kept[-1][1]:
            continue
        if kind == "step":
            kept.append((point[0], kept[-1][1]))
        kept.append(point)
    if kept[-1][0] < points[-1][0]:
        kept.append(points[-1])
    return kept


def evolution(data):
    g = Graphic(335, placement="!tb")
    g.key(324,lines=True)
    temp = Axis(g, 54, 439, 201, 287, (0,35), (36,120))
    charge = Axis(g, 54, 325, 38, 158, (0,35), (0,205))
    terminal = Axis(g, 352, 427, 38, 158, (0,3), (0,205))
    budget = data["budget"]
    (rest,) = data["operating_phases_s"]
    for axis, ticks in ((temp,[40,60,80,100,120]),(charge,[0,50,100,150,200])):
        axis.area(rest,axis.ylim[0],35,axis.ylim[1],"rest")
        axis.axes(list(range(0,36,5)),ticks,
                  xlabel="Mission time (s)" if axis is charge else "",
                  ylabel=r"Temperature ($^\circ$C)" if axis is temp else "Settled rainflow")
        axis.vline(rest,"axis",.6,"dash pattern=on 1.5bp off 2bp")
        for block in (10,20):
            axis.vline(block)
    terminal.area(0,budget,3,terminal.ylim[1],"alert")
    terminal.axes([], [0,50,100,150,200], right=True)
    temp.title("(a) Peak junction-temperature bound")
    charge.title("(b) Settled charge over time")
    terminal.title("(c) Terminal charge")
    x,y = temp.p(32.5,116)
    g.label(x,y,"Rest",size=8.2)
    x,y = temp.p(15,116)
    g.label(x,y,"Motoring",size=8.2)
    for axis in (charge,terminal):
        axis.hline(budget,"limit",.85,"dash pattern=on 4bp off 2.5bp")
    x,y = charge.p(1.0,budget)
    g.label(x,y+4.2,"Budget","south west",8,"limit")

    t = data["time_s"]
    for key in ("soft","hard","thermal"):
        row = data["selectors"][key]
        stroke, shape, style, _ = CHOICES[key]
        for axis, pairs, mode in (
            (temp,list(zip(t[1:],row["temperature_bound_C"],strict=True)),"line"),
            (charge,list(zip(t,row["settled_charge"],strict=True)),"step"),
        ):
            axis.start_clip()
            axis.g.line([axis.p(*point) for point in series(pairs,mode)],stroke,1.15,style)
            axis.stop_clip()
        pos = {"thermal":.42,"hard":1.5,"soft":2.55}[key]
        end = row["terminal_charge"]
        x,y = terminal.p(pos,end)
        g.marker(x,y,shape,stroke,3.05,width=1.05)
        if key == "thermal":
            g.label(x+6,y+1,f"{end:.2f}","west",7.6,stroke,bold=True)
        else:
            g.label(x,y-7,f"{end:.2f}","north",7.3,stroke,bold=True)
    first_over = next((pair for pair in zip(t,data["selectors"]["thermal"]["settled_charge"])
                       if pair[1] > budget),None)
    if first_over is not None:
        g.marker(*charge.p(*first_over),"circle","blue",2.15,width=.85)
    g.label(389,15,"After cooldown",size=8.5,stroke="ink")
    caption = (
        "Forced replay of the three selections from the measured-phase-current library. "
        "Panel (a) shows the largest intersample temperature bound in each 0.1~s window. Panel (b) shows "
        "the maximum settled rainflow charge across devices sampled at the same interval. The thermal "
        "selection is already above budget during motoring, as indicated by the open circle at the first sampled exceedance. "
        "Panel (c) uses the same charge scale and "
        "includes the modelled cooldown endpoint and the count of remaining half cycles. Both "
        "rainflow-based selections are below the budget after this final count."
    )
    return g.finish("fig:phase-replay-curves",caption)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("curves", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    raw = args.result.read_bytes()
    curves = json.loads(args.curves.read_bytes())
    assert curves["result_sha256"] == sha256(raw).hexdigest()
    report = json.loads(raw)
    assert len(report["catalogue"]) == 86 and report["primary"]["distinct_within"] == 3
    assert report["budget"] == curves["budget"]
    for selector, row in report["primary"]["picks"].items():
        assert curves["selectors"][selector]["action_sha256"] == row["action_sha256"]
        assert curves["selectors"][selector]["terminal_charge"] == row["RF_max"]
    args.destination.mkdir(parents=True,exist_ok=True)
    for name, plot in (("phase_service_map",scatter(report)),("phase_replay_curves",evolution(curves))):
        (args.destination / f"{name}.tex").write_text(plot,encoding="utf-8",newline="\n")


if __name__ == "__main__":
    main()
