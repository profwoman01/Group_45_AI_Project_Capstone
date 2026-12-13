import pandas as pd

# Build 120-row bilingual intent dataset (4 intents x 15 families x 2 languages = 120 rows)
# Splits by family: 10 train families (80 rows), 2.5? Let's do exact family split per intent:
# 15 families per intent -> 10 train (20 rows), 2 val (4 rows), 3 test (6 rows) -> Total: 80 train, 16 val, 24 test = 120 rows!
# Or across 60 families total: 40 train (80 rows), 10 val (20 rows), 10 test (20 rows) -> exact 80/20/20!
# Let's make sure every split has all 4 intents:
# Train: 10 families per intent = 40 families = 80 rows (20 per intent)
# Val:   2 or 3 families per intent -> 10 families total (3, 3, 2, 2) = 20 rows (6, 6, 4, 4)
# Test:  2 or 3 families per intent -> 10 families total (2, 2, 3, 3) = 20 rows (4, 4, 6, 6)
# Every intent has 15 families (30 rows), and every split has all 4 intents and zero family overlap!

families = [
    # --- INTENT 1: deadlines (15 families: FAM-01 to FAM-15) ---
    ("FAM-01", "deadlines", "train", "When is the final closing date for the 2026/2027 bursary application?", "When dem go finally close dis 2026/2027 bursary application?"),
    ("FAM-02", "deadlines", "train", "Can I still submit my bursary form on June 10?", "I fit still submit my bursary form on June 10?"),
    ("FAM-03", "deadlines", "train", "What time does the bursary portal shut down on the closing day?", "Which time bursary portal go lock on di last day?"),
    ("FAM-04", "deadlines", "train", "Has the bursary application deadline been extended or brought forward?", "Dem extend di bursary closing date abi dem bring am forward?"),
    ("FAM-05", "deadlines", "train", "How long after the closing date will shortlisted students receive an email?", "After application close, how many weeks e go take before shortlisted people see email?"),
    ("FAM-06", "deadlines", "train", "Within how many working days is the bursary money paid after the final list comes out?", "How many working days e go take before dem pay di bursary money after final list comot?"),
    ("FAM-07", "deadlines", "train", "What are the opening and closing hours for physical verification at Room 14?", "From which time to which time dem dey do physical verification for Room 14?"),
    ("FAM-08", "deadlines", "train", "How early before the deadline must I report a Remita RRR generation issue?", "How many hours before closing date I suppose report RRR portal wahala?"),
    ("FAM-09", "deadlines", "train", "Is physical verification open on weekends or only Monday to Friday?", "Dem dey do physical verification on weekend abi na only Monday reach Friday?"),
    ("FAM-10", "deadlines", "train", "Will the portal accept late document uploads after 11:59 PM on the due date?", "Portal go still gree collect late upload after 11:59 PM on di deadline day?"),
    ("FAM-11", "deadlines", "val", "What is the new amended closing date for the undergraduate bursary?", "Wetin be di new amended closing date for dis undergraduate bursary?"),
    ("FAM-12", "deadlines", "val", "Am I too late to apply if I try submitting on 8 June 2026?", "I don late to apply if I try submit on 8 June 2026?"),
    ("FAM-13", "deadlines", "val", "How many days does Treasury take to disburse funds once verification is published?", "How many days Treasury dey take send alert once dem publish verification list?"),
    ("FAM-14", "deadlines", "test", "Did the May 20 amendment change the June 12 deadline to June 5?", "Dat May 20 amendment change di June 12 deadline reach June 5?"),
    ("FAM-15", "deadlines", "test", "By what deadline must RRR validation complaints reach the helpdesk counter?", "Before which time RRR validation complaint must reach helpdesk counter?"),

    # --- INTENT 2: eligibility (15 families: FAM-16 to FAM-30) ---
    ("FAM-16", "eligibility", "train", "What is the minimum CGPA required for returning students in Arts and Management?", "Wetin be di minimum CGPA wey returning students for Arts and Management must get?"),
    ("FAM-17", "eligibility", "train", "Can a part-time or sandwich student apply for the LVUT bursary grant?", "Part-time or sandwich student fit apply for dis LVUT bursary grant?"),
    ("FAM-18", "eligibility", "train", "Are final-year spillover students qualified to receive the bursary?", "Final-year spillover students qualify to collect dis bursary?"),
    ("FAM-19", "eligibility", "train", "How many carryover courses am I allowed to have and still remain eligible?", "How many carryover courses person fit get and still qualify for bursary?"),
    ("FAM-20", "eligibility", "train", "Can I apply if I already hold a TETFund or NNPC scholarship?", "I fit still apply if I don already get TETFund or NNPC scholarship?"),
    ("FAM-21", "eligibility", "train", "What percentage of my session tuition fees must I pay before applying?", "How many percent of my school fees I must don pay before I fit apply?"),
    ("FAM-22", "eligibility", "train", "Did the May 25 notice lower the CGPA cutoff for Engineering students?", "Dat May 25 notice reduce di CGPA cutoff for Engineering students?"),
    ("FAM-23", "eligibility", "train", "Is a student with an active disciplinary sanction allowed to apply?", "Student wey get disciplinary case fit apply for dis grant?"),
    ("FAM-24", "eligibility", "train", "Can I use my parent's bank account or a microfinance wallet for disbursement?", "I fit use my papa bank account or microfinance wallet collect di bursary?"),
    ("FAM-25", "eligibility", "train", "Does the 2.75 CGPA rule apply to Environmental Design students too?", "Dat 2.75 CGPA rule reach Environmental Design students too?"),
    ("FAM-26", "eligibility", "val", "I am in 300 Level Physical Sciences with a 2.82 CGPA; do I qualify?", "I dey 300 Level Physical Sciences and my CGPA na 2.82; I qualify?"),
    ("FAM-27", "eligibility", "val", "Who qualifies for the special need or indigent student supplement?", "Na who qualify for dat indigent or special need student supplement?"),
    ("FAM-28", "eligibility", "val", "Can a state scholarship beneficiary combine that award with the LVUT bursary?", "Person wey dey collect state scholarship fit join am with LVUT bursary?"),
    ("FAM-29", "eligibility", "test", "If I have three failed courses from last session, am I disqualified?", "If I get three carryover courses from last session, dem go disqualify me?"),
    ("FAM-30", "eligibility", "test", "I have only paid 50 percent of my tuition fees; can I still apply?", "Na only 50 percent of my tuition fees I don pay; I fit still apply?"),

    # --- INTENT 3: required_documents (15 families: FAM-31 to FAM-45) ---
    ("FAM-31", "required_documents", "train", "Which four mandatory documents must every bursary applicant upload?", "Which four compulsory papers every bursary applicant must upload?"),
    ("FAM-32", "required_documents", "train", "What extra academic document is required for students in 200 Level and above?", "Which extra school paper 200 Level students and above must upload?"),
    ("FAM-33", "required_documents", "train", "What should a 100 Level student upload instead of a departmental transcript?", "Wetin 100 Level student go upload instead of departmental transcript?"),
    ("FAM-34", "required_documents", "train", "Does my first semester course registration form need a stamp before scanning?", "My first semester course form need stamp before I scan am?"),
    ("FAM-35", "required_documents", "train", "Will the screening team accept a bank transfer screenshot instead of an official receipt?", "Screening people go collect bank transfer screenshot instead of official bursary receipt?"),
    ("FAM-36", "required_documents", "train", "Who needs to endorse my unofficial transcript from the Exams and Records portal?", "Na who suppose sign or endorse my unofficial transcript from Exams and Records?"),
    ("FAM-37", "required_documents", "train", "What document proves my disability status for the physically challenged grant?", "Which paper go show say I get disability for dat physically challenged grant?"),
    ("FAM-38", "required_documents", "train", "Where do I get the attestation required for the indigent student supplement?", "Where I go collect dat attestation paper for indigent student supplement?"),
    ("FAM-39", "required_documents", "train", "In what file format must all supporting documents be uploaded on the portal?", "Which file format we suppose use upload all our supporting papers for portal?"),
    ("FAM-40", "required_documents", "train", "What identity records must match my bank account name and BVN?", "Which ID details must match my bank account name and BVN?"),
    ("FAM-41", "required_documents", "val", "Do I need an LGA Certificate of Origin to complete my bursary upload?", "I need LGA Certificate of Origin to complete my bursary upload?"),
    ("FAM-42", "required_documents", "val", "What happens if I upload a blurry scan or an unstamped course form?", "Wetin go happen if I upload blurry scan or course form wey dem no stamp?"),
    ("FAM-43", "required_documents", "test", "List the papers a 200 Level student needs to attach on the bursary portal.", "List di papers wey 200 Level student need attach for bursary portal."),
    ("FAM-44", "required_documents", "test", "Is a JAMB admission letter required for returning 300 Level applicants?", "Returning 300 Level student need upload JAMB admission letter?"),
    ("FAM-45", "required_documents", "test", "Which medical proof is needed for the physically challenged student grant?", "Which medical proof dem need for physically challenged student grant?"),

    # --- INTENT 4: fees (15 families: FAM-46 to FAM-60) ---
    ("FAM-46", "fees", "train", "How much is the portal processing fee for standard undergraduate applicants?", "How much be di portal processing fee for normal undergraduate applicants?"),
    ("FAM-47", "fees", "train", "Is the 2,500 naira bursary processing fee refundable if I am not selected?", "Dat 2,500 naira processing fee dey refundable if dem no pick me?"),
    ("FAM-48", "fees", "train", "How much annual grant does a standard Arts or Management student receive?", "How much annual grant normal Arts or Management student dey collect?"),
    ("FAM-49", "fees", "train", "What is the annual bursary award amount for Engineering and Applied Sciences?", "How much be di yearly bursary money for Engineering and Applied Sciences?"),
    ("FAM-50", "fees", "train", "Do indigent or physically challenged students pay any portal processing fee?", "Indigent or physically challenged students dey pay any portal processing fee?"),
    ("FAM-51", "fees", "train", "Through which payment channel is the bursary processing fee paid?", "Through which payment channel person dey pay di bursary processing fee?"),
    ("FAM-52", "fees", "train", "How much is the annual grant for the indigent student supplement?", "How much be di annual grant for indigent student supplement?"),
    ("FAM-53", "fees", "train", "What is the grant amount approved for physically challenged students?", "How much grant dem approve for physically challenged students?"),
    ("FAM-54", "fees", "train", "Can I collect my approved bursary grant in cash at the Bursary counter?", "I fit collect my approved bursary money as cash for Bursary counter?"),
    ("FAM-55", "fees", "train", "Is the bursary paid in installments or as a single lump-sum transfer?", "Dem dey pay di bursary small-small abi na one-time lump sum transfer?"),
    ("FAM-56", "fees", "val", "Why is the STEM bursary grant higher than the standard undergraduate grant?", "Why STEM bursary grant plenty pass di standard undergraduate grant?"),
    ("FAM-57", "fees", "val", "How do indigent applicants bypass the portal processing fee payment?", "How indigent applicants dey bypass dat portal processing fee payment?"),
    ("FAM-58", "fees", "test", "Compare the processing fee and annual award for STEM versus Arts students.", "Compare di processing fee and yearly grant for STEM versus Arts students."),
    ("FAM-59", "fees", "test", "How much grant money does a physically challenged applicant pay to apply and receive?", "How much physically challenged applicant dey pay to apply and how much dem go collect?"),
    ("FAM-60", "fees", "test", "Can I get a refund on my Remita RRR fee if I change my mind after paying?", "I fit collect refund for my Remita RRR fee if I change my mind after I don pay?"),
]

rows = []
idx = 1
for fam_id, intent, split, en_text, pcm_text in families:
    rows.append({
        "request_id": f"REQ-{idx:03d}",
        "family_id": fam_id,
        "split": split,
        "language": "en",
        "intent": intent,
        "text": en_text
    })
    idx += 1
    rows.append({
        "request_id": f"REQ-{idx:03d}",
        "family_id": fam_id,
        "split": split,
        "language": "pcm",
        "intent": intent,
        "text": pcm_text
    })
    idx += 1

df = pd.DataFrame(rows)

# Verification checks
print("Total rows:", len(df))
print("\nSplit counts:\n", df["split"].value_counts())
print("\nIntent x Split table:\n", pd.crosstab(df["intent"], df["split"], margins=True))
print("\nLanguage x Split table:\n", pd.crosstab(df["language"], df["split"], margins=True))

# Family leakage check
train_fams = set(df[df["split"]=="train"]["family_id"])
val_fams = set(df[df["split"]=="val"]["family_id"])
test_fams = set(df[df["split"]=="test"]["family_id"])
print("\nFamily overlaps (must all be 0):",
      len(train_fams & val_fams),
      len(train_fams & test_fams),
      len(val_fams & test_fams))

df.to_csv("bilingual_intent_dataset.csv", index=False)
print("\nSaved bilingual_intent_dataset.csv successfully.")