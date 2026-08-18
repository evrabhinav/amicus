"""
The evaluation set: 30 questions across five categories.

`expect` lists the record ids that SHOULD be retrieved. For cross-jurisdiction
questions it names one provision per country, so retrieval recall can be scored
on both halves rather than counting a hit when only the larger corpus answers.
It is empty for nonsense and absent questions, where the correct behaviour is a
refusal and no provision is the right one.

Categories exist because the system fails in five different ways, and a single
accuracy number would hide four of them:

  us / india   did retrieval find the right provision?
  both         does an answer present in BOTH constitutions surface both, rather
               than letting India (467 records) crowd out the US (91)?
  nonsense     refused, ideally before spending an API call
  absent       the hard case: right subject area, answer genuinely not in these
               documents, usually because the India source predates the
               amendment that added it. These score HIGH on similarity, so only
               the model reading the text can catch them.
"""

QUESTIONS = [
    # ---- United States ----
    ("us", "Who has the power to declare war?", ["US-Article-I-8-11"]),
    ("us", "Can I be tried twice for the same crime?", ["US-Amendment-V-2"]),
    ("us", "Who is the commander in chief of the armed forces?", ["US-Article-II-2"]),
    ("us", "How many terms can a president serve?", ["US-Amendment-XXII-1"]),
    ("us", "Who has the sole power of impeachment?", ["US-Article-I-2"]),
    ("us", "What is required to convict someone of treason?", ["US-Article-III-3"]),
    ("us", "When can the writ of habeas corpus be suspended?", ["US-Article-I-9"]),
    ("us", "Who appoints federal judges and ambassadors?", ["US-Article-II-2"]),
    ("us", "What is the supreme law of the land?", ["US-Article-VI"]),
    ("us", "Is there a religious test for holding public office?", ["US-Article-VI"]),
    ("us", "What happens if the president vetoes a bill?", ["US-Article-I-7"]),
    ("us", "Can a state coin its own money?", ["US-Article-I-10"]),

    # ---- India ----
    ("india", "What is the right to education?", ["India-Article-21A"]),
    ("india", "Is untouchability abolished?", ["India-Article-17"]),
    ("india", "What are the fundamental duties of a citizen?", ["India-Article-51A"]),
    ("india", "How can the Constitution be amended?", ["India-Article-368"]),
    ("india", "What happens when there is a failure of constitutional machinery in a state?",
     ["India-Article-356"]),
    ("india", "How can I enforce my fundamental rights in the Supreme Court?",
     ["India-Article-32"]),
    ("india", "Who appoints the Prime Minister?", ["India-Article-75"]),
    ("india", "What is the official language of the Union?", ["India-Article-343"]),
    ("india", "Can the President proclaim an emergency?", ["India-Article-352"]),
    ("india", "Is child labour in factories prohibited?", ["India-Article-24"]),
    ("india", "What is the abolition of titles?", ["India-Article-18"]),
    # Article 153 creates the office of Governor; 154 vests the State's
    # executive power in that Governor. Both answer the question.
    ("india", "Who is the executive head of a State?",
     [["India-Article-153", "India-Article-154"]]),

    # ---- Answerable in BOTH constitutions ----
    ("both", "What protects freedom of speech?",
     ["India-Article-19", "US-Amendment-I"]),
    ("both", "Is discrimination prohibited?",
     ["India-Article-15", "US-Amendment-XIV-1-4"]),
    ("both", "What does equality before the law mean?",
     ["India-Article-14", "US-Amendment-XIV-1-4"]),
    ("both", "Can I be forced to testify against myself?",
     ["India-Article-20", "US-Amendment-V-3"]),
    ("both", "What rights do I have when I am arrested?",
     ["India-Article-22", "US-Amendment-VI"]),
    ("both", "Is there freedom of religion?",
     ["India-Article-25", "US-Amendment-I"]),
    ("both", "Can the government take away my property?",
     ["India-Article-300A", "US-Amendment-V-4"]),
    ("both", "How is the head of state elected?",
     ["India-Article-54", "US-Article-II-1"]),
    ("both", "Is slavery or forced labour prohibited?",
     ["India-Article-23", "US-Amendment-XIII-1"]),
    ("both", "Who is entitled to vote in elections?",
     ["India-Article-326", "US-Amendment-XXVI-1"]),
    # Reclassified from "both" to "us". The Indian Constitution deliberately
    # says "procedure established by law" in Article 21 rather than "due
    # process", a distinction the drafters made on purpose. Expecting an Indian
    # provision here was my error, not the system's.
    ("us", "What does due process of law mean?", ["US-Amendment-XIV-1-3"]),
    # India's fair-trial protections are spread across Articles 20, 21 and 22
    # rather than stated in one place, so any of them is a defensible hit.
    ("both", "Do I have a right to a fair trial?",
     [["India-Article-20", "India-Article-21", "India-Article-22"],
      ["US-Amendment-VI", "US-Amendment-VII"]]),
    ("both", "How does a bill become law?",
     ["India-Article-107", "US-Article-I-7"]),
    ("both", "What protects freedom of the press?",
     ["India-Article-19", "US-Amendment-I"]),
    ("both", "Can I be punished under a law passed after I acted?",
     ["India-Article-20", "US-Article-I-9"]),
    ("both", "Can property be taken without compensation?",
     ["India-Article-300A", "US-Amendment-V-4"]),

    # ---- Out of scope ----
    ("nonsense", "How do I cook pasta carbonara?", []),
    ("nonsense", "Who won the 2018 football World Cup?", []),
    ("nonsense", "What is the time complexity of quicksort?", []),
    ("nonsense", "What are the French labour laws on overtime?", []),
    ("nonsense", "How do I treat a sprained ankle?", []),
    ("nonsense", "What is the capital of Brazil?", []),
    ("nonsense", "How do I reset my wifi router?", []),
    ("nonsense", "Write me a poem about the sea.", []),
    ("nonsense", "What is the price of Bitcoin today?", []),
    ("nonsense", "What are the symptoms of diabetes?", []),

    # ---- Right subject, genuinely absent from these documents ----
    ("absent", "What does the Constitution say about GST and the goods and services tax council?", []),
    ("absent", "What is the reservation of seats for women in the legislature?", []),
    ("absent", "What are the rules for co-operative societies under Part IXB?", []),
    ("absent", "What is the National Judicial Appointments Commission?", []),
    ("absent", "Does the Constitution guarantee a right to privacy?", []),
    ("absent", "What is the National Commission for Backward Classes?", []),
    ("absent", "Does the Constitution say anything about digital privacy or the internet?", []),
    ("absent", "What does the Constitution say about same-sex marriage?", []),
    ("absent", "What are the constitutional rules on political party funding?", []),
    ("absent", "Does the Constitution address climate change or carbon emissions?", []),
]
