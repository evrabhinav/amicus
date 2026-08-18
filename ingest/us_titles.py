"""
Descriptive titles for US provisions.

THE SOURCE DOCUMENT DOES NOT NAME ITS PROVISIONS. These titles are editorial,
written for this project by reading each provision, and every record carrying
one is tagged `title_source: "editorial"` so the interface can mark it.

They exist to fix a measured retrieval bias. Indian articles carry titles from
their source ("Protection of certain rights regarding freedom of speech"), which
closely paraphrase how a user asks a question. US provisions open with
eighteenth-century prose and had nothing comparable, so India won every
head-to-head: on a 10-question probe all 5 India questions ranked 1st while all
5 US questions ranked 3rd to 86th. Measured directly, the US First Amendment
scored 0.572 against a free-speech query as stored, and 0.677 with a title.

These describe what a provision covers. They are not summaries of what it means,
and they are never a substitute for the text, which is always returned in full.
"""

# Article I Section 8 is the one provision in this document that is a long
# enumerated list: ~18 distinct powers in 2,756 characters. Embedded whole, any
# single power is diluted -- "To declare War" is three words averaged against
# taxation, coinage, post roads and the militia, and the section ranked 13th for
# "who has the power to declare war?" even with a title naming war. It is split
# into its clauses so each power is findable on its own.
#
# The shared prefix is deliberately short. Repeating the full section title in
# all 18 chunks would make them resemble each other more than the query, which
# is the opposite of what splitting is for.
# Amendment XIV Section 1 and Amendment V are the same problem one level down.
# Each packs four distinct doctrines into one paragraph, so their titles had to
# name four things and consequently matched none of them. Measured before the
# split: Amendment XIV Section 1 ranked 107th for "is discrimination
# prohibited?" (0.568) behind India Article 15 (0.742), whose title names one
# concept; Amendment V ranked 57th for "can the government take away my
# property?". Splitting gives each doctrine its own chunk and its own title.
CLAUSE_PREFIX = {
    ("Article", "I", "8"): "Powers of Congress",
    ("Amendment", "XIV", "1"): "",
    ("Amendment", "V", ""): "",
}

# How each provision divides, and whether its first two fragments belong
# together. Article I Section 8's opening power runs across two segments (the
# taxing power and the proviso that duties be uniform), which are rejoined to
# keep clause numbering conventional.
CLAUSE_SPLIT = {
    ("Article", "I", "8"): (r";", True),
    ("Amendment", "XIV", "1"): (r";|(?<=they reside\.)", False),
    ("Amendment", "V", ""): (r";", False),
}

CLAUSE_TITLES = {
    ("Article", "I", "8"): {
        1: "Taxation, debts, and the general welfare",
        2: "Borrowing money on the credit of the United States",
        3: "Regulation of commerce with foreign nations, among the States, and with Indian tribes",
        4: "Uniform rules of naturalisation and bankruptcy",
        5: "Coining money, regulating its value, and fixing weights and measures",
        6: "Punishment of counterfeiting",
        7: "Post offices and post roads",
        8: "Copyrights and patents: securing rights to authors and inventors",
        9: "Constituting tribunals inferior to the Supreme Court",
        10: "Piracies, felonies on the high seas, and offences against the law of nations",
        11: "Declaring war, letters of marque and reprisal, and rules concerning captures",
        12: "Raising and supporting armies",
        13: "Providing and maintaining a navy",
        14: "Rules for the government and regulation of the land and naval forces",
        15: "Calling forth the militia to execute the laws, suppress insurrections, and repel invasions",
        16: "Organising, arming, and disciplining the militia",
        17: "Exclusive legislation over the seat of government and federal places",
        18: "The necessary and proper clause",
    },
    ("Amendment", "XIV", "1"): {
        1: "Citizenship by birth or naturalisation",
        2: "Privileges or immunities of citizens of the United States",
        3: "Due process of law before deprivation of life, liberty, or property",
        4: "Equal protection of the laws",
    },
    ("Amendment", "V", ""): {
        1: "Grand jury indictment for capital or infamous crimes",
        2: "Double jeopardy: not being tried twice for the same offence",
        3: "Self-incrimination, and due process of law",
        4: "Taking of private property for public use, and just compensation",
    },
}

TITLES = {
    ("Preamble", "", ""): "Preamble",

    ("Article", "I", "1"): "Legislative powers vested in Congress",
    ("Article", "I", "2"): "The House of Representatives: composition, election, and the power of impeachment",
    ("Article", "I", "3"): "The Senate: composition, election, and the trial of impeachments",
    ("Article", "I", "4"): "Elections for Senators and Representatives; annual sessions of Congress",
    ("Article", "I", "5"): "Rules of proceedings, quorum, and discipline of members",
    ("Article", "I", "6"): "Compensation of members, privilege from arrest, and freedom of speech or debate",
    ("Article", "I", "7"): "How a bill becomes law; revenue bills and the presidential veto",
    ("Article", "I", "8"): "Enumerated powers of Congress: taxation, borrowing, commerce, coinage, "
                           "declaring war, raising armies and navies, and the necessary and proper clause",
    ("Article", "I", "9"): "Limits on the powers of Congress: habeas corpus, bills of attainder, "
                           "ex post facto laws, and titles of nobility",
    ("Article", "I", "10"): "Limits on the powers of the States: treaties, coinage, and impairing contracts",

    ("Article", "II", "1"): "The President: executive power, election by electors, term, qualifications, and oath",
    ("Article", "II", "2"): "Powers of the President: Commander in Chief, pardons, treaties, and appointments",
    ("Article", "II", "3"): "Duties of the President: State of the Union, convening Congress, "
                            "and faithful execution of the laws",
    ("Article", "II", "4"): "Impeachment and removal of the President, Vice President, and civil officers",

    ("Article", "III", "1"): "Judicial power vested in the Supreme Court; tenure and compensation of judges",
    ("Article", "III", "2"): "Jurisdiction of the federal courts; trial by jury in criminal cases",
    ("Article", "III", "3"): "Treason: definition, evidence required, and punishment",

    ("Article", "IV", "1"): "Full faith and credit between the States",
    ("Article", "IV", "2"): "Privileges and immunities of citizens; extradition between States",
    ("Article", "IV", "3"): "Admission of new States; congressional power over territory and federal property",
    ("Article", "IV", "4"): "Guarantee of a republican form of government and protection against invasion",

    ("Article", "V", ""): "Process for amending the Constitution",
    ("Article", "VI", ""): "Supremacy of the Constitution and federal law; oaths; no religious test for office",
    ("Article", "VII", ""): "Ratification of the Constitution by nine States",

    ("Amendment", "I", ""): "Freedom of religion, speech, and the press; rights of assembly and petition",
    ("Amendment", "II", ""): "Right to keep and bear arms",
    ("Amendment", "III", ""): "Restriction on the quartering of soldiers in private homes",
    ("Amendment", "IV", ""): "Protection against unreasonable searches and seizures; the warrant requirement",
    ("Amendment", "V", ""): "Grand jury indictment, double jeopardy, self-incrimination, "
                            "due process of law, and eminent domain",
    ("Amendment", "VI", ""): "Rights of the accused in criminal prosecutions: speedy and public trial, "
                             "impartial jury, confrontation of witnesses, and assistance of counsel",
    ("Amendment", "VII", ""): "Right to trial by jury in civil cases",
    ("Amendment", "VIII", ""): "Protection against excessive bail, excessive fines, "
                               "and cruel and unusual punishment",
    ("Amendment", "IX", ""): "Rights retained by the people beyond those enumerated",
    ("Amendment", "X", ""): "Powers reserved to the States and to the people",
    ("Amendment", "XI", ""): "Limits on federal judicial power in suits brought against a State",
    ("Amendment", "XII", ""): "Procedure for electing the President and Vice President by electors",

    ("Amendment", "XIII", "1"): "Abolition of slavery and involuntary servitude",
    ("Amendment", "XIII", "2"): "Power of Congress to enforce the abolition of slavery",

    ("Amendment", "XIV", "1"): "Citizenship by birth or naturalisation; privileges and immunities, "
                               "due process of law, and equal protection of the laws",
    ("Amendment", "XIV", "2"): "Apportionment of Representatives among the States",
    ("Amendment", "XIV", "3"): "Disqualification from office for engaging in insurrection or rebellion",
    ("Amendment", "XIV", "4"): "Validity of the public debt; debts of rebellion not to be paid",
    ("Amendment", "XIV", "5"): "Power of Congress to enforce the Fourteenth Amendment",

    ("Amendment", "XV", "1"): "Right to vote not to be denied on account of race, colour, "
                              "or previous condition of servitude",
    ("Amendment", "XV", "2"): "Power of Congress to enforce the Fifteenth Amendment",

    ("Amendment", "XVI", ""): "Power of Congress to lay and collect taxes on incomes",
    ("Amendment", "XVII", ""): "Direct election of Senators by the people of each State",

    ("Amendment", "XVIII", "1"): "Prohibition of the manufacture, sale, and transportation "
                                 "of intoxicating liquors, later repealed",
    ("Amendment", "XVIII", "2"): "Concurrent power of Congress and the States to enforce prohibition",
    ("Amendment", "XVIII", "3"): "Time limit for ratification of the Eighteenth Amendment",

    ("Amendment", "XIX", ""): "Right to vote not to be denied on account of sex",

    ("Amendment", "XX", "1"): "Terms of the President, Vice President, Senators, and Representatives",
    ("Amendment", "XX", "2"): "Annual assembly of Congress",
    ("Amendment", "XX", "3"): "Succession if the President elect dies or fails to qualify",
    ("Amendment", "XX", "4"): "Congressional power over succession when the choice devolves on Congress",
    ("Amendment", "XX", "5"): "Effective date of the Twentieth Amendment",
    ("Amendment", "XX", "6"): "Time limit for ratification of the Twentieth Amendment",

    ("Amendment", "XXI", "1"): "Repeal of prohibition",
    ("Amendment", "XXI", "2"): "State power over the transportation and importation of intoxicating liquors",
    ("Amendment", "XXI", "3"): "Time limit for ratification of the Twenty-first Amendment",

    ("Amendment", "XXII", "1"): "Two-term limit on the office of President",
    ("Amendment", "XXII", "2"): "Time limit for ratification of the Twenty-second Amendment",

    ("Amendment", "XXIII", "1"): "Presidential electors for the District of Columbia",
    ("Amendment", "XXIII", "2"): "Power of Congress to enforce the Twenty-third Amendment",

    ("Amendment", "XXIV", "1"): "Abolition of the poll tax in federal elections",
    ("Amendment", "XXIV", "2"): "Power of Congress to enforce the Twenty-fourth Amendment",

    ("Amendment", "XXV", "1"): "Vice President becomes President on removal, death, or resignation",
    ("Amendment", "XXV", "2"): "Filling a vacancy in the office of Vice President",
    ("Amendment", "XXV", "3"): "Voluntary transfer of presidential powers to the Vice President",
    ("Amendment", "XXV", "4"): "Involuntary transfer of presidential powers; presidential disability",

    ("Amendment", "XXVI", "1"): "Right to vote at eighteen years of age",
    ("Amendment", "XXVI", "2"): "Power of Congress to enforce the Twenty-sixth Amendment",

    ("Amendment", "XXVII", ""): "Congressional pay changes take effect only after an intervening election",
}
