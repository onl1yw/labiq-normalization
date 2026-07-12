MATCH_RULES = """Decision rules:
1. The analyte or component must be the same.
2. Specimen, measurement property, scale, time characteristic, and explicit method define the
   observable. A hard conflict in any known field excludes a candidate.
3. Units may differ only when they represent compatible quantities. Mass, molar, count,
   percentage, ratio, and qualitative detection are not interchangeable.
4. A qualitative value such as NIL, negative, reactive, or normal is evidence for a qualitative
   observable when no numeric unit is printed.
5. Panel and reference interval are supporting context. Do not use them as the primary identity.
6. If the row is a heading, note, placeholder, malformed OCR, or the correct concept is absent,
   return no_match.
7. If required evidence is missing and multiple candidates differ only by an unknown specimen,
   method, or scale, return ambiguous and list the plausible IDs.
8. For match, selected_fsli_id must be copied exactly from one candidate. Candidate order is random
   and carries no meaning.
"""
