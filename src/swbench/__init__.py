"""swbench: leave-one-well-out benchmark of the information that sparse
post-stack seismic data add to well control.

Reference implementation of the workflow described in Sections 4.1-4.8 and
Algorithm 1 of the accompanying manuscript (Shushan Basin, Western Desert,
Egypt). The field data are proprietary; the package ships with a synthetic
data generator so that every table and figure can be regenerated.
"""
__version__ = "0.1.0"

HORIZONS_TEN = ["Bahariya", "AEB-1", "AEB-2", "AEB-3A", "AEB-3C", "AEB-3D",
                "AEB-3E", "AEB-6", "Masajid", "Paleozoic"]
HORIZONS_FOUR = ["Bahariya", "AEB-1", "Masajid", "Paleozoic"]
MEMBERS = ["AEB-1", "AEB-2", "AEB-3A", "AEB-3C", "AEB-3D", "AEB-3E", "AEB-6"]
# Five groups used in Section 5.9.1 / Fig. 9
MEMBER_GROUPS5 = {"AEB-1": 0, "AEB-2": 1, "AEB-3A": 2, "AEB-3C": 2,
                  "AEB-3D": 3, "AEB-3E": 3, "AEB-6": 4}
