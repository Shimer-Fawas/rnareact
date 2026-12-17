"""Parsing RNA structures and extracting the geometry this project conditions on.

Two jobs:

1. Turn an mmCIF or PDB file into a per-residue view of an RNA chain.
2. Measure the specific interatomic distances Deenalattha et al. 2026
   (doi:10.1093/nar/gkag672) found to correlate with DMS reactivity across
   non-canonical pairs. Those are the regression targets for the auxiliary
   geometric heads, so they are defined here once and used everywhere.

Leontis-Westhof *classification* is delegated to DSSR or Barnaba (see
``data/annotate_pairs.py``). What lives here is pair *detection* and exact
geometry, both of which are well defined and testable without either tool.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = [
    "Residue",
    "RnaChain",
    "load_rna_chains",
    "DEENALATTHA_ATOM_PAIRS",
    "pair_atom_distances",
    "detect_base_pairs",
]

RNA_RESIDUES = frozenset({"A", "C", "G", "U"})

#: Residue names that are modified forms we map back to the parent base. The
#: PDB chem-comp dictionary is authoritative; this covers the common ones so a
#: tRNA does not lose half its residues.
MODIFIED_TO_PARENT = {
    "PSU": "U", "5MU": "U", "4SU": "U", "H2U": "U", "2MU": "U", "70U": "U",
    "1MA": "A", "2MA": "A", "6MA": "A", "MIA": "A", "T6A": "A", "RIA": "A",
    "1MG": "G", "2MG": "G", "7MG": "G", "M2G": "G", "OMG": "G", "YG": "G",
    "YYG": "G", "G7M": "G", "QUO": "G",
    "5MC": "C", "OMC": "C", "4OC": "C", "3MC": "C",
    "I": "A", "UR3": "U", "5BU": "U", "CBR": "C",
}

#: Atom pairs whose distance Deenalattha et al. regressed against reactivity,
#: keyed by the base pair they characterise. The reported coefficients of
#: determination are in the comments; the project's auxiliary heads predict
#: these distances directly.
DEENALATTHA_ATOM_PAIRS: dict[tuple[str, str], tuple[str, str]] = {
    ("A", "G"): ("P", "P"),        # R2 = 0.51 (n = 122), 0.62 with later structures
    ("G", "A"): ("P", "P"),
    ("C", "A"): ("O3'", "C2'"),    # R2 = 0.51 (n = 48)
    ("A", "C"): ("C2'", "O3'"),
    ("C", "C"): ("O3'", "OP2"),    # R2 = 0.64 (n = 35)
}

#: Glycosidic nitrogen, used as the base anchor for pair detection.
GLYCOSIDIC_N = {"A": "N9", "G": "N9", "C": "N1", "U": "N1"}

#: Watson-Crick edge donor/acceptor atoms, used for the H-bond count.
WC_EDGE_ATOMS = {
    "A": ("N1", "N6"),
    "G": ("N1", "N2", "O6"),
    "C": ("N3", "N4", "O2"),
    "U": ("N3", "O4", "O2"),
}

#: Ring atoms defining each base plane.
BASE_RING_ATOMS = {
    "A": ("N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4"),
    "G": ("N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4"),
    "C": ("N1", "C2", "N3", "C4", "C5", "C6"),
    "U": ("N1", "C2", "N3", "C4", "C5", "C6"),
}


@dataclass
class Residue:
    """One nucleotide: its identity, its position in the chain, its atoms."""

    index: int                      # 0-based position within the parsed chain
    resseq: int                     # author numbering, for cross-referencing
    insertion: str                  # author insertion code, usually ""
    name: str                       # parent base: A, C, G or U
    original_name: str              # as deposited, e.g. PSU
    # Defaulted and placed last so positional construction keeps working;
    # load_rna_chains always sets it, and "" means "the only chain".
    chain_id: str = ""
    atoms: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def key(self) -> tuple[int, str]:
        return (self.resseq, self.insertion)

    def atom(self, name: str) -> np.ndarray | None:
        return self.atoms.get(name)

    def base_centroid(self) -> np.ndarray | None:
        names = BASE_RING_ATOMS.get(self.name, ())
        pts = [self.atoms[n] for n in names if n in self.atoms]
        if len(pts) < 3:
            return None
        return np.mean(pts, axis=0)

    def base_normal(self) -> np.ndarray | None:
        """Unit normal of the base plane, by SVD over the ring atoms."""
        names = BASE_RING_ATOMS.get(self.name, ())
        pts = np.array([self.atoms[n] for n in names if n in self.atoms])
        if len(pts) < 3:
            return None
        centred = pts - pts.mean(axis=0)
        # Smallest singular vector is the plane normal.
        normal = np.linalg.svd(centred)[2][-1]
        return normal / np.linalg.norm(normal)


@dataclass
class RnaChain:
    """A single RNA chain, as a list of residues in sequence order."""

    chain_id: str
    residues: list[Residue]
    source: str = ""

    def __len__(self) -> int:
        return len(self.residues)

    @property
    def sequence(self) -> str:
        return "".join(r.name for r in self.residues)

    def coords(self, atom: str = "C1'") -> tuple[np.ndarray, list[int]]:
        """Coordinates of one atom per residue, plus the residue indices kept."""
        xyz, keep = [], []
        for r in self.residues:
            a = r.atom(atom)
            if a is not None:
                xyz.append(a)
                keep.append(r.index)
        return (np.array(xyz) if xyz else np.zeros((0, 3))), keep

    def all_atom_coords(self) -> tuple[np.ndarray, list[int]]:
        """Every heavy atom, with each atom's residue index. For lDDT."""
        xyz, ridx = [], []
        for r in self.residues:
            for name, a in sorted(r.atoms.items()):
                if name.startswith("H"):
                    continue
                xyz.append(a)
                ridx.append(r.index)
        return (np.array(xyz) if xyz else np.zeros((0, 3))), ridx


def _parent_base(resname: str) -> str | None:
    resname = resname.strip().upper()
    if resname in RNA_RESIDUES:
        return resname
    if resname in MODIFIED_TO_PARENT:
        return MODIFIED_TO_PARENT[resname]
    # Single-letter deposits of RNA sometimes appear as "RA"/"RU".
    if len(resname) == 2 and resname[0] == "R" and resname[1] in RNA_RESIDUES:
        return resname[1]
    return None


def read_structure(path, *, model: int = 1):
    """Read an mmCIF or PDB file, tolerating absent optional columns.

    Returns ``(array, is_integrative)``.

    Integrative/hybrid models (mmCIF with ``ihm_*`` categories) omit
    ``pdbx_PDB_ins_code`` and most ``auth_*`` fields, which biotite reads
    unconditionally -- ``get_structure`` raises ``KeyError`` on them. Rather
    than special-case one column, missing optional columns are filled with
    empty values and the read is retried, so any similarly sparse deposition
    parses instead of being lost.

    ``is_integrative`` matters beyond parsing: those coordinates are computed
    from restraints rather than measured, and those restraints often include
    chemical probing. They are not experimental structures and training a
    reactivity-conditioned model on them would be circular, so callers should
    normally exclude them.
    """
    import biotite.structure.io.pdb as pdb
    import biotite.structure.io.pdbx as pdbx

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".pdb", ".ent"}:
        f = pdb.PDBFile.read(str(path))
        return pdb.get_structure(f, model=model), False
    if suffix not in {".cif", ".mmcif", ".bcif"}:
        raise ValueError(f"unsupported structure format: {path.suffix}")

    f = pdbx.CIFFile.read(str(path))
    block = f.block
    is_integrative = any(str(k).startswith("ihm_") for k in block.keys())

    for _ in range(8):
        try:
            return pdbx.get_structure(f, model=model), is_integrative
        except KeyError as exc:
            missing = exc.args[0] if exc.args else None
            if not isinstance(missing, str):
                raise
            cat = block["atom_site"]
            if missing in cat.keys():
                raise
            n = len(cat["id"].as_array())
            cat[missing] = pdbx.CIFColumn([""] * n)
    raise ValueError(f"{path.name}: could not parse after filling optional columns")


def load_rna_chains(
    path: str | Path,
    *,
    model: int = 1,
    min_length: int = 1,
    keep_modified: bool = True,
) -> list[RnaChain]:
    """Read every RNA chain from an mmCIF or PDB file.

    Only the first model is read by default, which matches the convention used
    by Melfi et al. for NMR ensembles. Non-RNA chains, waters, ions and ligands
    are dropped; modified nucleotides are mapped to their parent base unless
    ``keep_modified`` is False.
    """
    import biotite.structure as struc
    import biotite.structure.io.pdb as pdb
    import biotite.structure.io.pdbx as pdbx

    path = Path(path)
    array, _integrative = read_structure(path, model=model)

    array = array[~struc.filter_solvent(array)]
    array = array[array.element != "H"]

    chains: list[RnaChain] = []
    # NOTE: struc.get_chains() is not unique across biotite versions -- 1.6
    # returns the chain id at the start of each contiguous block, so a chain
    # split by interleaved ions comes back several times (1EHZ gives
    # ['A','A','A','A']). Deduplicate ourselves, preserving file order.
    chain_ids = list(dict.fromkeys(str(c) for c in array.chain_id))
    for chain_id in chain_ids:
        sub = array[array.chain_id == chain_id]
        if len(sub) == 0:
            continue
        residues: list[Residue] = []
        seen: set[tuple[int, str]] = set()
        for atom in sub:
            key = (int(atom.res_id), str(atom.ins_code or "").strip())
            parent = _parent_base(str(atom.res_name))
            if parent is None:
                continue
            if not keep_modified and str(atom.res_name).upper() not in RNA_RESIDUES:
                continue
            if key not in seen:
                seen.add(key)
                residues.append(
                    Residue(
                        index=len(residues),
                        chain_id=chain_id,
                        resseq=key[0],
                        insertion=key[1],
                        name=parent,
                        original_name=str(atom.res_name).upper(),
                    )
                )
            # Atoms of a residue are contiguous in a well-formed file; guard anyway.
            if residues and residues[-1].key == key:
                residues[-1].atoms[str(atom.atom_name)] = np.asarray(
                    atom.coord, dtype=float
                )
        if len(residues) >= min_length:
            chains.append(
                RnaChain(chain_id=str(chain_id), residues=residues, source=str(path))
            )
    return chains


def pair_atom_distances(
    chain: RnaChain, i: int, j: int
) -> dict[str, float]:
    """Distances for one residue pair, including the Deenalattha atom pairs.

    Returns the generic backbone and base distances for every pair, plus the
    pair-type-specific distance when the two bases are one of the mismatches
    Deenalattha regressed. Missing atoms yield ``nan`` rather than an
    exception, because deposited structures routinely lack terminal
    phosphates.
    """
    ri, rj = chain.residues[i], chain.residues[j]

    def dist(a_name: str, b_name: str) -> float:
        a, b = ri.atom(a_name), rj.atom(b_name)
        if a is None or b is None:
            return float("nan")
        return float(np.linalg.norm(a - b))

    out = {
        "P_P": dist("P", "P"),
        "C1p_C1p": dist("C1'", "C1'"),
        "N_N": dist(GLYCOSIDIC_N[ri.name], GLYCOSIDIC_N[rj.name]),
        "O3p_C2p": dist("O3'", "C2'"),
        "O3p_OP2": dist("O3'", "OP2"),
    }
    key = (ri.name, rj.name)
    if key in DEENALATTHA_ATOM_PAIRS:
        a_name, b_name = DEENALATTHA_ATOM_PAIRS[key]
        out["deenalattha_pair"] = f"{a_name}-{b_name}"
        out["deenalattha_distance"] = dist(a_name, b_name)
    else:
        out["deenalattha_pair"] = ""
        out["deenalattha_distance"] = float("nan")
    return out


def merge_chains(chains: list[RnaChain]) -> RnaChain:
    """Pool several chains into one, so detection can see inter-chain pairs.

    Residues keep their own ``chain_id`` and within-chain ``index``, so the
    detector can still tell sequence separation from chain boundaries and the
    output can report each partner's true chain.
    """
    if not chains:
        raise ValueError("no chains to merge")
    if len(chains) == 1:
        return chains[0]
    residues = [r for chain in chains for r in chain.residues]
    return RnaChain(
        source=chains[0].source,
        chain_id="+".join(c.chain_id for c in chains),
        residues=residues,
    )


def detect_base_pairs(
    chain: RnaChain,
    *,
    max_centroid_distance: float = 10.0,
    min_centroid_distance: float = 4.5,
    max_normal_angle: float = 65.0,
    min_inplane_angle: float = 50.0,
    max_hbond_distance: float = 3.4,
    min_hbonds: int = 1,
    min_separation: int = 2,
) -> list[tuple[int, int]]:
    """Detect which residues form a base pair, by geometry alone.

    This finds the interaction *network* -- which nucleotides pair -- not the
    Leontis-Westhof family, which needs DSSR or Barnaba. The criteria:

    * base centroids between ``min_centroid_distance`` and
      ``max_centroid_distance`` apart -- the lower bound rejects stacked bases,
      which sit about 3.4 A apart;
    * base planes roughly coplanar (normals within ``max_normal_angle``);
    * the centroid-to-centroid vector lying near the base plane rather than
      along the normal (``min_inplane_angle``). This is the discriminator that
      separates pairing from stacking: for stacked bases the vector runs along
      the normal, for paired bases it runs through the edges;
    * at least ``min_hbonds`` polar contacts between the two bases' edge atoms.

    Validated against yeast tRNA-Phe (PDB 1EHZ) in ``tests/test_structure.py``,
    where it recovers all 21 cloverleaf pairs.
    """
    n = len(chain.residues)
    centroids: list[np.ndarray | None] = [r.base_centroid() for r in chain.residues]
    normals: list[np.ndarray | None] = [r.base_normal() for r in chain.residues]

    pairs: list[tuple[int, int]] = []
    for i in range(n):
        ci, ni = centroids[i], normals[i]
        if ci is None or ni is None:
            continue
        for j in range(i + 1, n):
            cj, nj = centroids[j], normals[j]
            if cj is None or nj is None:
                continue
            # Sequence separation only means anything inside one chain. Applied
            # across chains it would discard the first two pairs of every
            # duplex -- in a two-strand duplex, every pair is inter-chain.
            ri_, rj_ = chain.residues[i], chain.residues[j]
            if ri_.chain_id == rj_.chain_id and abs(rj_.index - ri_.index) < min_separation:
                continue
            sep = cj - ci
            d_centroid = float(np.linalg.norm(sep))
            if not (min_centroid_distance <= d_centroid <= max_centroid_distance):
                continue
            cos = abs(float(np.dot(ni, nj)))
            cos = min(1.0, max(-1.0, cos))
            if np.degrees(np.arccos(cos)) > max_normal_angle:
                continue
            # Reject stacking: the separation vector must lie near the base
            # plane, i.e. far from the normal.
            unit_sep = sep / d_centroid
            inplane = min(
                _angle_to_plane(unit_sep, ni), _angle_to_plane(unit_sep, nj)
            )
            if inplane < min_inplane_angle:
                continue
            if _count_edge_contacts(
                chain.residues[i], chain.residues[j], max_hbond_distance
            ) >= min_hbonds:
                pairs.append((i, j))
    return pairs


def _angle_to_plane(unit_vector: np.ndarray, normal: np.ndarray) -> float:
    """Angle in degrees between a unit vector and a base's normal.

    0 degrees means the vector runs along the normal, which is what stacked
    bases look like. 90 degrees means it lies in the base plane, which is what
    an edge-to-edge pair looks like. Larger is therefore more pair-like, which
    is how ``min_inplane_angle`` reads.
    """
    cos = abs(float(np.dot(unit_vector, normal)))
    cos = min(1.0, max(-1.0, cos))
    return float(np.degrees(np.arccos(cos)))


def _count_edge_contacts(a: Residue, b: Residue, cutoff: float) -> int:
    """Donor/acceptor contacts between two bases' polar edge atoms."""
    polar_a = [v for k, v in a.atoms.items() if k[0] in "NO" and not k.endswith("'")]
    polar_b = [v for k, v in b.atoms.items() if k[0] in "NO" and not k.endswith("'")]
    if not polar_a or not polar_b:
        return 0
    pa = np.array(polar_a)
    pb = np.array(polar_b)
    d = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=-1)
    return int((d < cutoff).sum())
