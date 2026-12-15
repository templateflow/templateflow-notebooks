# -*- coding: utf-8 -*-
# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
"""
Utilities for plotting all templates in the TemplateFlow Archive.
"""
import numpy as np
import nibabel as nb
import templateflow.api as tflow
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from nilearn.plotting import plot_surf


def plot_all_templates():
    to_plot = tflow.templates()
    mni = [t for t in to_plot if t[:3] == "MNI"]
    others = [t for t in to_plot if t[:3] != "MNI"]
    to_plot = mni + others
    n_templates = len(to_plot)
    n_rows = int(np.ceil(np.sqrt(n_templates)))
    n_cols = int(np.ceil(n_templates / n_rows))
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
    fig.tight_layout()
    for i, tpl in enumerate(to_plot):
        row_idx = i % n_rows
        col_idx = i // n_rows
        ax = axs[row_idx, col_idx]
        template_tile(tpl, ax=ax, fig=fig)
    return fig


def template_tile(tpl, ax=None, fig=None):
    """
    Plot a tile for a single template.
    """
    if fig is None:
        fig = plt.figure(figsize=(6, 5))
    if ax is None:
        ax = plt.gca()

    if tpl[:3] == "MNI":
        facecolor = "#88BBDD"
        display_name = tpl[3:]
    else:
        facecolor = "#999999"
        display_name = tpl

    patch_outer = patches.FancyBboxPatch(
        (0, 0),
        1.8,
        1.4,
        linewidth=0,
        edgecolor=None,
        facecolor=facecolor,
        boxstyle="round,rounding_size=0.15",
    )
    patch_inner = patches.FancyBboxPatch(
        (0.5, 0.1),
        1.2,
        1.2,
        linewidth=0,
        edgecolor=None,
        facecolor="#000000",
        boxstyle="round,rounding_size=0.12",
    )

    (x_start, y_start, x_dim, y_dim) = ax.get_position().bounds

    # A surface comes back as a path, a volume as an array
    tpl_img = get_image_and_mask(tpl)

    axes_kwargs = {}
    if not isinstance(tpl_img, np.ndarray):
        axes_kwargs["projection"] = "3d"
        axes_kwargs["rasterized"] = True

    img_ax = fig.add_axes(
        ((0.19 * x_dim) + x_start, (0.1 * y_dim) + y_start, 0.8 * x_dim, 0.8 * y_dim),
        **axes_kwargs,
    )

    template_view(tpl_img, img_ax)

    ax.add_patch(patch_outer)
    ax.add_patch(patch_inner)

    # TODO: font size should be scaled to the axis size
    # instead of hard coded
    fontsize = min(30, 500 / len(display_name)) + 5
    ax.annotate(
        text=display_name,
        xy=(0.12, 0.5),
        xycoords="axes fraction",
        ha="center",
        va="center",
        rotation="vertical",
        fontsize=fontsize,
        fontfamily="Whitney",
        weight="bold",
        linespacing=0.0001,
    )

    ax.set_xlim(-0.3, 2.1)
    ax.set_ylim(-0.3, 1.7)
    ax.axis("off")


def search_for_images(query, specification, search_key=None, search_vals=None):
    """
    Helper utility for volumetric fetching.
    """
    for spec in specification:
        query_cur = query.copy()
        query_cur.update(spec)
        if search_key is not None:
            for search_val in search_vals:
                search = {search_key: search_val}
                path = tflow.get(**query_cur, **search)
                if path:
                    break
        else:
            path = tflow.get(**query_cur)
        if not isinstance(path, list):
            break
    return path


def search_for_surfaces(query, search_key, search_vals):
    """
    Helper utility for surface fetching.
    """
    if search_key is not None:
        for search_val in search_vals:
            search = {search_key: search_val}
            path = tflow.get(**query, **search)
            if path:
                break

    return path


def first_cohort(tpl):
    """
    The first cohort of a template, or None for templates without cohorts.
    """
    cohorts = tflow.get_metadata(tpl).get("cohort", {})
    return min(int(cohort) for cohort in cohorts) if cohorts else None


def get_image_and_mask(tpl):
    """
    Fetch an image and a mask for plotting a template.

    Templates with surfaces are shown with a surface (its path is returned),
    the others with a masked volume (its data array is returned).
    """
    cohort = first_cohort(tpl)

    surf_query = {
        "template": tpl,
        "cohort": cohort,
        "hemi": "R",
        "density": ["10k", "32k"],
        "desc": None,
        "space": None,
        "extension": ".surf.gii",
    }
    priority_list_surf = ("inflated", "pial", "sphere")
    surf_path = search_for_surfaces(surf_query, "suffix", priority_list_surf)
    if surf_path:
        return surf_path[0] if isinstance(surf_path, list) else surf_path

    priority_list_vol = ("T1w", "T2w", "T1map", "T2starw", "PDw")
    img_query = {
        "template": tpl,
        "cohort": cohort,
        "resolution": 1,
        "extension": ".nii.gz",
    }

    tpl_img_path = []
    for suffix in priority_list_vol:
        tpl_img_path = tflow.get(**img_query, suffix=suffix, desc=None)

        if not tpl_img_path:
            tpl_img_path = tflow.get(**img_query, suffix=suffix, desc="brain")

        if tpl_img_path:
            break

    if tpl_img_path and isinstance(tpl_img_path, list):
        tpl_img_path = tpl_img_path[0]

    tpl_img = nb.load(tpl_img_path).get_fdata()

    # Brain masks of any resolution: the first one on the image's grid is applied
    # (no mask on that grid: skip masking)
    tpl_mask_paths = tflow.get(
        tpl,
        cohort=cohort,
        suffix="mask",
        desc="brain",
        hemi=None,
        atlas=None,
        extension=".nii.gz",
    )
    if not isinstance(tpl_mask_paths, list):
        tpl_mask_paths = [tpl_mask_paths]

    for tpl_mask_path in tpl_mask_paths:
        tpl_mask = np.asanyarray(nb.load(tpl_mask_path).dataobj) > 0.0
        if tpl_img.shape == tpl_mask.shape:
            tpl_img[~tpl_mask] = 0.0
            break

    return tpl_img


def template_view(tpl_img, ax):
    """
    Obtain a view on a template image (a surface path or a volume array).
    """
    if not isinstance(tpl_img, np.ndarray):
        ax.set_facecolor("black")
        plot_surf(
            surf_mesh=str(tpl_img),
            hemi="right",
            view="lateral",
            axes=ax,
            engine="matplotlib",
        )
        return

    # some templates, like RESILIENT, have a lot of negative
    # values, so we'll use the absolute value to select a good slice
    slc_idx = np.abs(tpl_img).sum((0, 1)).argmax()
    slc = np.flipud(tpl_img[:, :, slc_idx].T)
    slc = slc[(np.abs(slc).sum(1) > 0), :]
    slc = slc[:, (np.abs(slc).sum(0) > 0)]
    y, x = slc.shape
    if y > x:
        to_plot = np.zeros((y, y))
        start = int(np.floor((y - x) / 2))
        end = start + x
        to_plot[:, start:end] = slc
    elif x > y:
        to_plot = np.zeros((x, x))
        start = int(np.floor((x - y) / 2))
        end = start + y
        to_plot[start:end, :] = slc
    else:
        to_plot = slc

    ax.imshow(to_plot, cmap="bone")
    ax.axis("off")
