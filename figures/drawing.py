"""Small drawings: suns, rain clouds, forecast cards, verdicts. Units are inches on a canvas whose y axis points down."""
import numpy as np

from look import AMBER, INK, PALE, RIGHT, Circle, FancyBboxPatch, Outline, PathPatch

DRY, WET, CLOUD = '#fdf0d5', '#dbe8f2', '#6f7f8f'


def box(ax, x, y, w, h, color, r=.03, edge=None, lw=.7, z=1):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f'round,pad={r},rounding_size={r}', fc=color, ec=edge or 'none', lw=lw if edge else 0, zorder=z))


def sun(ax, x, y, r, z=3):
    for a in np.arange(0, 2 * np.pi, np.pi / 4):
        ax.plot([x + r * .72 * np.cos(a), x + r * np.cos(a)], [y + r * .72 * np.sin(a), y + r * np.sin(a)], color=AMBER, lw=r * 9, solid_capstyle='round', zorder=z)
    ax.add_patch(Circle((x, y), r * .5, fc=AMBER, zorder=z))


def cloud(ax, x, y, r, color=CLOUD, z=3):
    for dx, dy, s in ((-.45, .08, .32), (0, -.12, .45), (.45, .05, .34)):
        ax.add_patch(Circle((x + dx * r, y + dy * r), s * r, fc=color, zorder=z))
    box(ax, x - .72 * r, y + .02 * r, 1.46 * r, .4 * r, color, r=.19 * r, z=z)


def rain(ax, x, y, r, z=3):
    cloud(ax, x, y - .22 * r, r, z=z)
    for dx in (-.38, .02, .42):
        ax.plot([x + dx * r, x + (dx - .16) * r], [y + .42 * r, y + .85 * r], color=RIGHT, lw=r * 11, solid_capstyle='round', zorder=z)


def day(ax, x, y, s, wet, icon=True):
    box(ax, x, y, s, s, WET if wet else DRY, r=s * .16)
    if icon:
        (rain if wet else sun)(ax, x + s / 2, y + s / 2, s * .36)


def card(ax, x, y, w, h, who, chance, color):
    """A forecaster: a coloured edge, a name, and the chance of rain it announces every day."""
    box(ax, x, y, w, h, PALE, r=.05)
    box(ax, x, y, .055, h, color, r=.0275)
    ax.text(x + .13, y + h * .26, who, size=8, va='center', color=INK)
    rain(ax, x + .25, y + h * .67, .15)
    ax.text(x + w - .08, y + h * .66, f'{100 * chance:.0f}%', size=13, va='center', ha='right', color=INK)


def chip(ax, x, y, w, h, words, tint, edge=None):
    """A verdict: black words on a tint, with a coloured edge."""
    box(ax, x, y, w, h, tint, r=h * .3, edge=edge, lw=.9)
    ax.text(x + w / 2, y + h * .54, words, size=8, va='center', ha='center', color=INK)


def polygon(ax, points, color, z=1):
    ax.add_patch(PathPatch(Outline(points), fc=color, zorder=z))


def bridge(ax, x, y, s, color=CLOUD, z=3):
    """A deck on two arches, `s` wide, its middle at (x, y)"""
    ax.plot([x - s / 2, x + s / 2], [y - .16 * s] * 2, color=color, lw=s * 9, solid_capstyle='butt', zorder=z)
    a = np.linspace(np.pi, 2 * np.pi, 20)
    for m in (-.25, .25):
        ax.plot(x + m * s + .22 * s * np.cos(a), y + .22 * s + .26 * s * np.sin(a), color=color, lw=s * 6, solid_capstyle='butt', zorder=z)


def drop(ax, x, y, s, color=RIGHT, z=3):
    """A drop of water"""
    a = np.linspace(-.2 * np.pi, 1.2 * np.pi, 24)
    ax.add_patch(PathPatch(Outline([(x, y - .52 * s), *zip(x + .32 * s * np.cos(a), y + .14 * s + .32 * s * np.sin(a)), (x, y - .52 * s)]), fc=color, zorder=z))


def drive(ax, x, y, s, color=CLOUD, z=3):
    """A hard drive: a case with its disk"""
    box(ax, x - .34 * s, y - .46 * s, .68 * s, .92 * s, color, r=.08 * s, z=z)
    ax.add_patch(Circle((x, y - .1 * s), .24 * s, fc='white', zorder=z + .1))
    ax.add_patch(Circle((x, y - .1 * s), .07 * s, fc=color, zorder=z + .2))


def car(ax, x, y, s, color=CLOUD, z=3):
    """A car from the side"""
    box(ax, x - .5 * s, y - .08 * s, s, .28 * s, color, r=.08 * s, z=z)
    polygon(ax, [(x - .32 * s, y - .04 * s), (x - .2 * s, y - .32 * s), (x + .14 * s, y - .32 * s), (x + .3 * s, y - .04 * s)], color, z=z)
    for m in (-.27, .27):
        ax.add_patch(Circle((x + m * s, y + .2 * s), .12 * s, fc=color, ec='white', lw=s * 4, zorder=z + .1))


def program(ax, x, y, s, color=CLOUD, z=3):
    """A sheet with lines of a program"""
    box(ax, x - .36 * s, y - .46 * s, .72 * s, .92 * s, color, r=.06 * s, z=z)
    for k, (a, b) in enumerate(((-.24, .1), (-.12, .22), (-.12, .06), (-.24, .16))):
        ax.plot([x + a * s, x + b * s], [y + (.21 * k - .3) * s] * 2, color='white', lw=s * 5, solid_capstyle='butt', zorder=z + .1)


ICONS = {'bridges': bridge, 'water': drop, 'drives': drive, 'roads': car, 'software': program}


__all__ = [n for n in dir() if not n.startswith('_')]
