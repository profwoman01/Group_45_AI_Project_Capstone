import re
import pandas as pd

raw_csv = """doc_id,title,format,date,version,sections_or_rows,permission,notes
DOC-001,2026/2027 Undergraduate Bursary Grant Call for Applications,PDF,2026-05-01,v1.0,P1-P4,Original fictional work - CC-BY-4.0 / Permitted for CampusDesk AI,Base bursary call; deadline later amended by DOC-002
DOC-002,Amendment Notice: Extension of 2026/2027 Bursary Application Deadline,PDF,2026-05-20,v1.1,P1-P2,Original fictional work - CC-BY-4.0 / Permitted for CampusDesk AI,Dated amendment overriding DOC-001 P3 deadline only
DOC-003,Mandatory Supporting Documents & Verification Checklist,PDF,2026-05-04,v1.0,P1-P3,Original fictional work - CC-BY-4.0 / Permitted for CampusDesk AI,Specifies required documents and departmental stamp rule
DOC-004,Academic & Standing Eligibility Criteria for Bursary Applicants,PDF,2026-05-06,v1.0,P1-P3,Original fictional work - CC-BY-4.0 / Permitted for CampusDesk AI,CGPA thresholds, carryover rules, and scholarship overlap rules
DOC-005,Bursary Disbursement & Student Bank Account Guidelines,PDF,2026-05-10,v1.0,P1-P3,Original fictional work - CC-BY-4.0 / Permitted for CampusDesk AI,Payment timeline, NIN/BVN matching, and disbursement rules
DOC-006,Amendment Notice: Revision of Minimum CGPA for Engineering & Sciences,PDF,2026-05-25,v1.1,P1-P2,Original fictional work - CC-BY-4.0 / Permitted for CampusDesk AI,Second dated amendment lowering CGPA cutoff for STEM faculties only
DOC-007,Bursary Helpdesk Hours, Physical Verification Venues & Escalation Contacts,PDF,2026-05-12,v1.0,P1-P2,Original fictional work - CC-BY-4.0 / Permitted for CampusDesk AI,Office locations, verification windows, and contact channels
DOC-008,2026/2027 Session Approved Bursary Award Tiers & Processing Fees,CSV,2026-05-02,v1.0,ROW-01 to ROW-06,Original fictional work - CC-BY-4.0 / Permitted for CampusDesk AI,Tabular fee and grant schedule across student categories"""

pattern = re.compile(
    r"^(DOC-\d+),(.+?),(PDF|CSV),(\d{4}-\d{2}-\d{2}),(v[\d.]+),(.+?),(Original fictional work - [^,]+),(.+)$"
)
columns = [
    "doc_id",
    "title",
    "format",
    "date",
    "version",
    "sections_or_rows",
    "permission",
    "notes",
]

records = []
for line in raw_csv.strip().splitlines()[1:]:
  match = pattern.match(line.strip())
  if not match:
    raise ValueError(f"Could not parse line: {line}")
  records.append(list(match.groups()))

df = pd.DataFrame(records, columns=columns)
df["date"] = pd.to_datetime(df["date"])
df_sorted = df.sort_values("date").reset_index(drop=True)

print("Rows:", len(df_sorted))
print("Formats:\n", df_sorted["format"].value_counts())
print("Versions:\n", df_sorted["version"].value_counts())
display(df_sorted)

# Optional: save a properly quoted CSV for standard pandas.read_csv()
df_sorted.to_csv("bursary_docs_clean.csv", index=False)