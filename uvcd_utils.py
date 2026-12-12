"""uvcd_utils.py

Shared helper functions for the UVCD analysis.

"""

import re
import pandas as pd

__all__ = ["extract_weller_base", "create_mapping_preserve_codes",
           "calc_weller_weeks"]

# The UVCD data set stores a Weller key as the base code, five zeros, then the severity
# letter: '01Ab00000S'. The encoding table uses the short form '01AbS'.
_WELLER_KEY_RE = re.compile(r"([A-Za-z0-9]+?)0{5}([LMSG])")


def extract_weller_base(code):
    """
    Convert a UVCD Weller key to the short form used by the encoding table.

    Parameters:
        code : str or float
            A key such as '01Ab00000S'.
            Missing values (NaN, None,'') return 'None'.

    Returns:
        str or None
            The short key (``'01AbS'``), or the input unchanged if it does not
            match the expected pattern, or ``None`` for missing input.

    Examples:
        >>> extract_weller_base('01Ab00000S')
            '01AbS'
        >>> extract_weller_base('01AbS')
            '01AbS'
    """
    if code is None or (isinstance(code, float) and pd.isna(code)):
        return None
    if isinstance(code, str) and code == "":
        return None

    code_str = str(code).strip()
    if not code_str:
        return None

    match = _WELLER_KEY_RE.match(code_str)
    if match:
        return match.group(1) + match.group(2)
    return code_str


def create_mapping_preserve_codes(df_mapping, key_col="Schlüssel", value_col="Text"):
    """
    Build a {code: text} dict from a DGUV key sheet, keeping the codes intact.

    The DGUV key sheets store codes with leading zeros ('019'). If the
    column is read as text (always load them with dtype={key_col: str}) 
    the zeros survive. If it is read as a number, '019' becomes '19' and
    the mapping silently stops matching. This function therefore takes the 
    code column as given and never converts it through int.

    Parameters:
        df_mapping : pandas.DataFrame
            One sheet of DGUV_Schluessel_ORT_ART_SEITE.xlsx.
        key_col : str
            Column holding the code, by default 'Schlüssel'.
        value_col : str
            Column holding the label, by default 'Text'.

    Returns:
        dict
            Mapping from code to label. Rows with a missing code or label are
            skipped, so that 'nan' never becomes a key.

    Examples:
        >>> sheet = pd.DataFrame({'Schlüssel': ['019', '027'], 'Text': ['Kopf', 'Hals']})
        >>> create_mapping_preserve_codes(sheet)
        {'019': 'Kopf', '027': 'Hals'}
    """
    mapping = {}
    for _, row in df_mapping.iterrows():
        code = row[key_col]
        text = row[value_col]
        if pd.isna(code) or pd.isna(text):
            continue
        mapping[str(code).strip()] = str(text).strip()
    return mapping


def classify_worker(occ_code):
    """
    Map a Weller occupational code to the occupational group used in this thesis.

    The UVCD records the occupational group of the insured person as a single
    letter in wellerOccupationGroup_diag1: 'K' for körperlich (physical
    work), 'M' for mental work, and 'G' for gemischt (mixed). Missing values
    are common and are returned as 'Unknown' rather than dropped, so that no
    case disappears from the analysis.

    Parameters:
        occ_code : str or float
            One-letter occupational code, e.g. 'K'. Missing values (NaN,
            None) return 'Unknown'.

    Returns:
        str
            'physical' for 'K', 'mental' for 'M', 'Unknown'
            otherwise. The return value is lower case except for 'Unknown',
            which matches the label used in the result tables.

    Notes:
        The comparison is case-insensitive and tolerant of whitespace, so ' k '
        is treated as 'K'. Any code that is not K or M — including
        G — falls through to 'Unknown' (see the warning below).

    Examples:
        >>> classify_worker('K')
        'physical'
        >>> classify_worker(' m ')
        'mental'
        >>> classify_worker(float('nan'))
        'Unknown'
    """
    if pd.isna(occ_code):
        return 'Unknown'
    code = str(occ_code).strip().upper()
    if code == 'M':
        return 'mental'
    elif code == 'K':
        return 'physical'
    return 'Unknown'


def calc_weller_weeks(row):
    """
    Compute the Weller prediction for one case, as applied in this thesis.

    The encoding table provides two durations: 'weller_auf', the prognosis for
    a complication-free course, and 'weller_auf_mental', a mental-work
    component. The rule subtracts the second from the first **only for insured
    persons in mental occupations**; for physical and unclassified occupations
    the forecast is 'weller_auf' unchanged.

    The result is clipped at zero, because a mental-health component larger than
    the total duration would otherwise produce a negative forecast that cannot
    correspond to an absence.

    Parameters:
        row : pandas.Series
            One row of the case table, containing the columns 'weller_auf',
            'weller_auf_mental' and 'worker_type'. The last must use the labels
            'mental', 'physical' or 'Unknown'.

    Returns:
        float
            Scik-Leave prediction duration in weeks, clipped at zero, or NaN if
            'weller_auf' is missing.

    Examples:
        >>> import pandas as pd
        >>> calc_weller_weeks(pd.Series({'weller_auf': 8, 'weller_auf_mental': 2, 'worker_type': 'mental'}))
        6
        >>> calc_weller_weeks(pd.Series({'weller_auf': 8, 'weller_auf_mental': 2, 'worker_type': 'physical'}))
        8
        >>> calc_weller_weeks(pd.Series({'weller_auf': 3, 'weller_auf_mental': 6, 'worker_type': 'mental'}))
        0
    """
    auf = row["weller_auf"]
    auf_mental = row["weller_auf_mental"]
    worker_type = row["worker_type"]

    if pd.isna(auf):
        return float("nan")

    if worker_type == "mental":
        weeks = auf - (0 if pd.isna(auf_mental) else auf_mental)
    else:
        weeks = auf

    return max(weeks, 0)

def wrap_text(text, width=40):
    """
    Wrap text to specified width, preserving words
    """
    if len(text) <= width:
        return text
    words = text.split()
    lines = []
    current_line = []
    current_length = 0
    
    for word in words:
        if current_length + len(word) + 1 <= width:
            current_line.append(word)
            current_length += len(word) + 1
        else:
            if current_line:
                lines.append(' '.join(current_line))
            current_line = [word]
            current_length = len(word) + 1
    
    if current_line:
        lines.append(' '.join(current_line))
    
    return '\n'.join(lines)
