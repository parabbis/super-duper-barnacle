# Colab: Runtime > Change runtime type > T4 GPU. Upload this file, then run:
#   !python finetune_smollm.py
import random, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "HuggingFaceTB/SmolLM2-135M"
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name).to(dev)

CORPUS = r"""
trajn a small ai model vased on my glorious  typo ridden messages
Toi massacre in japan
why canoli waa called Rape seed
imagine a canadian family seeing the permision slip about "a rrip to rape field nearby" and deciding that school is NOT safe
they are americans who moced there si they dint kniw much about agricukture so they pull their daughter from that schook
Svangleion manga vs anime
what faba fhink
Abolished provinces of PRC
sarcg a kut eaxg
Searcb avout each
which one was the most useless
list all my replies in plain text
copyable
list all my replies in plain text copyable
no numvees
trabslat3
US strikes on cuba
Oh my fucking god
complety useless. And rrying to stir up skmething after midterms
needless contrarianusm
IRAN WAR, CUBAN EAR, THE VENEZUELAN PRESIDENT BEING KIDNAPPED ETC
they failed at iran now trying something else
DUHHHH
Iran war be like
ENDS US HEGRMONY ON SECURITY OF HORMUZ AND PETROL
DEPLETES MILITARY STOCKS
REPLACES KHAMENINI WITH A YOUNGER KHAMENINI
MAKE IRAN BASICALLY GO "yeah we will have nukes go fuck yourself"
NOBRRGIME CHANGE
PARTY ANNHILATION
like this just proves cuban govermebt righr
do they ezpect
"jeez! the usbstriking our homes showed how evil pur goverment is! Lets hand our cointry away to us oligarchs yipeee"
i dony like cuban exiles. Like they are cheering for hwat essencially
"they took our PROPERTYY AWAY"
you mean the slave compound
Like it is getting to the point where they kind of hate their owj country. its fasvinating psyhcologically
like years of being told cuban govermwnt like that etc while having not much active positive association tonland i believe psycholigally demonizes
How much would ya bet they chose cuba cuz they dsint have enough long rangenmissiles for iran anymore so they had to resort to the budget option 💀💀💀
searchbhow bolsanaro ran aeway to america
no the FLAVIO
Argentina is not looking good rn
How. they tried ecertuhing. EVERYTJING
Is it time to send arbebtuna tonspace
why ehy why
Agrentina they failes at everytj8ng
i mean ecknkmically
wh6
WHY tho for each crisis since 1900
what if yhey uniomizrd
gemini hydrogen vs he
its models
why bothba3gon and hydrogen got ol yeller3d
helium
list all my replies in this chat in plakntext
how tachiyomi eztensions work
manga sides if being indexable and layouts making sense was an exam
why they all are super fuper F
list all my replies in plain text codeblcok
why thwre was such anti medicine streak in 90s in media and po cukture and this was labeled asnprogressive
more on this issue
This riae of defaulting to deug usage in america
Like they just refuse to treat people and they die
american cases
"drug seeking drug seeking!" like  a parrot in these cases
they are doing everytjing to not do their jobs. it is an avoidamce crisis
Epilepsy cases
search people who survived atleast
ehat if people doesnt have others to advocate for
rnglidh
i believe a lot of mean pepple are netering nursery. dont go witj "well therre isnno data for that etc" that bullshit and be a contrarian for nothkng.
Medicine generally. people who are pricks generally are entering medicine imho because solely of orestige and control
search about it
take thisnlink and modify it to pount to my second google account
you do nit have to rad oage
YES IT CAN. IDIOT. IT NEEDS TO CHOOSE MY SECOND ACCOUNT ORNEKSE THE OAGE CHOOSES MY MAIN ACCKUNT. CMON DO IT
in a codeblock so i can copy
its insane how much of anime is slop
how evangelion was made
waant gainax in financialbtroubke sincebthey became a thing
findbme a good cheap subcription for AI with coding agrnt support
by lira
more search
list all my replies in plain text codebkick
is seven nation army to is a bass  what stairway heavne is a guiatr
i meant as "Guitar shop kickout material'
list all my messgaes in plaintext codbeoock
What east asian kanguages supeisew me moat about esepeciwlly korean japanese vietnamese the Major tributirews is tgat they essentiqlly morphed their languages to be more like chinese. not just borroeing but the elotes essentialky created a merge langusge
enflish
classucal japanese
enflosg
K2 Crowley expedition
first K2 climb
Winter climb
shat are some expeditions that failed due to pure Incompotency
mountain expeidion specifially
Ezamples of commercial miubtaineering failurs
2012 sessob that Canadian nepalese woman that died
she basifslly jumped to everest before any other mountaneering and had summit fever on top
her "preparation" was cljmbing gyms which is fair AND WALKS AROUND TORONTO AREA WHICHBIS FUCKING SEA LEVEL
there is many mountains in canada as stepping stones
she was arrogant imho
arent younsupposed to stand at summit fornlike 5 mins then go down asap
What can you see from top of everest
what mountains that summit is less dangerous than base
What is el capitan
fucj
Yeah doorway is kind of popping but idk if it was like that befor
it may have been like thay before becaus ei remmeber seeing it before
whats takaichi shogunate
nah dude seaech up. this is actually happening antrhopic is sabotaging ML work. EVEN NOW THRY ARE OPENLY DISUCSSION BANNING AI WORK
..... lets be binest dude
.... Its acting way stupider, cant do basic stuff(dont come at me like "context polution, wrong harness" please)
List of catholic churchs in paris
in rome
smallest ones
i like very small but still non novelty churches
why so many churches
whats Opus dei
90 percent of "fabtasy cults" are juat barely hidden insults to catholicnchur⁷
1list all my messgaes in plaintext codbeoock
problems with western view of china in 90s,
they didnt really know how ccp and internalc hinese society worked at granular level
also i believe west infantilized eastern block and china
they didnt REALLY see them as people at times, solidarity etc sure but they kind of saw it like a ... movie perhaps??
yes movie is the right word
diaspora certainly didnt help
tianmen kind of raised the first ever alarm bells
stop trying to make it relate to me, like media treated communism as a legitimate ideolgoy as a noncomputable incompresible statemenet in 90s
Kwaśniewsk
the WHAT site
wah
i believe this is due to mccarthy's extended influence where people who understood and was entreenched in ground reality were sent to mccarrthy-career-crusher 9000
there was two classes of scohlars on this
also people i believe saw communist ğarty as just some monolith, when inside was just people going insane and shit during meeting(humor me please)
party was AND IS still and basically everybody is unsure what the fuck happened with lin biao.
i mean they can potray a confident thing but unsure about inside
search what experts think
his son was probably doing something, then kind of bundled his father in during escape
what was his physical condition
how tf running water sound triggers dşerhea
damn, kind of got sad, wtf happened to his body presumably
i meanby health, how tf this could haooen
liu shaoqi wtf happened to him
chinese performance in kkorean war
wtf was he thinking by "yeah lets go to yalu"
is yalu deep
is it a really major river apart from "DA BORDER RIVER"
i want to see mt. paektu
is there tours fro westeners
for china si
why EVERYTHING si a miniprogram
longer messages, why its so insane
how even the street chinese burger seller has fintech now
wait in america they TAKE THE CARD
WHY... WHY THEY CANT BRING THE LIL MACHINE
roujiamo vs burger
how miniprograms are made
WXML
what can you do in wechat
how to say when in chinese
WeCom
kai shin
weibo
usernames are more fun how do they handle that
oh is that why chinese usernames are sixteen pages lıong in translation
ruguo wo sha zhexie chi le wo de mama de mao, na wo hui dang zui fan ma?
THEY ATE MY MOM
"NI ZAI ZHE GE FANGZI HOU MIAN WEI SHEN ME SHA LE TAMEN?"  "TAMEN CHI LE WO DE MAMA"
how to say where
xianzai
哪 i hate the right most radical şn this
its so hard to write
i just always just squiggle it
who is davie 504
search up why he left italy for taiwan
list all my messgaes in plaintext codbeoock
trajn a small ai model vased on my glorious  typo ridden messages
Toi massacre in japan
why canoli waa called Rape seed
imagine a canadian family seeing the permision slip about "a rrip to rape field nearby" and deciding that school is NOT safe
they are americans who moced there si they dint kniw much about agricukture so they pull their daughter from that schook
Svangleion manga vs anime
what faba fhink
Abolished provinces of PRC
sarcg a kut eaxg
Searcb avout each
which one was the most useless
list all my replies in plain text
copyable
list all my replies in plain text copyable
no numvees
trabslat3
US strikes on cuba
Oh my fucking god
complety useless. And rrying to stir up skmething after midterms
needless contrarianusm
IRAN WAR, CUBAN EAR, THE VENEZUELAN PRESIDENT BEING KIDNAPPED ETC
they failed at iran now trying something else
DUHHHH
Iran war be like
ENDS US HEGRMONY ON SECURITY OF HORMUZ AND PETROL
DEPLETES MILITARY STOCKS
REPLACES KHAMENINI WITH A YOUNGER KHAMENINI
MAKE IRAN BASICALLY GO "yeah we will have nukes go fuck yourself"
NOBRRGIME CHANGE
PARTY ANNHILATION
like this just proves cuban govermebt righr
do they ezpect
"jeez! the usbstriking our homes showed how evil pur goverment is! Lets hand our cointry away to us oligarchs yipeee"
i dony like cuban exiles. Like they are cheering for hwat essencially
"they took our PROPERTYY AWAY"
you mean the slave compound
Like it is getting to the point where they kind of hate their owj country. its fasvinating psyhcologically
like years of being told cuban govermwnt like that etc while having not much active positive association tonland i believe psycholigally demonizes
How much would ya bet they chose cuba cuz they dsint have enough long rangenmissiles for iran anymore so they had to resort to the budget option 💀💀💀
searchbhow bolsanaro ran aeway to america
no the FLAVIO
Argentina is not looking good rn
How. they tried ecertuhing. EVERYTJING
Is it time to send arbebtuna tonspace
why ehy why
Agrentina they failes at everytj8ng
i mean ecknkmically
wh6
WHY tho for each crisis since 1900
what if yhey uniomizrd
gemini hydrogen vs he
its models
why bothba3gon and hydrogen got ol yeller3d
helium
list all my replies in this chat in plakntext
how tachiyomi eztensions work
manga sides if being indexable and layouts making sense was an exam
why they all are super fuper F
list all my replies in plain text codeblcok
why thwre was such anti medicine streak in 90s in media and po cukture and this was labeled asnprogressive
more on this issue
This riae of defaulting to deug usage in america
Like they just refuse to treat people and they die
american cases
"drug seeking drug seeking!" like  a parrot in these cases
they are doing everytjing to not do their jobs. it is an avoidamce crisis
Epilepsy cases
search people who survived atleast
ehat if people doesnt have others to advocate for
rnglidh
i believe a lot of mean pepple are netering nursery. dont go witj "well therre isnno data for that etc" that bullshit and be a contrarian for nothkng.
Medicine generally. people who are pricks generally are entering medicine imho because solely of orestige and control
search about it
take thisnlink and modify it to pount to my second google account
you do nit have to rad oage
YES IT CAN. IDIOT. IT NEEDS TO CHOOSE MY SECOND ACCOUNT ORNEKSE THE OAGE CHOOSES MY MAIN ACCKUNT. CMON DO IT
in a codeblock so i can copy
its insane how much of anime is slop
how evangelion was made
waant gainax in financialbtroubke sincebthey became a thing
findbme a good cheap subcription for AI with coding agrnt support
by lira
more search
list all my replies in plain text codebkick
is seven nation army to is a bass  what stairway heavne is a guiatr
i meant as "Guitar shop kickout material'
list all my messgaes in plaintext codbeoock
What east asian kanguages supeisew me moat about esepeciwlly korean japanese vietnamese the Major tributirews is tgat they essentiqlly morphed their languages to be more like chinese. not just borroeing but the elotes essentialky created a merge langusge
enflish
classucal japanese
enflosg
K2 Crowley expedition
first K2 climb
Winter climb
shat are some expeditions that failed due to pure Incompotency
mountain expeidion specifially
Ezamples of commercial miubtaineering failurs
2012 sessob that Canadian nepalese woman that died
she basifslly jumped to everest before any other mountaneering and had summit fever on top
her "preparation" was cljmbing gyms which is fair AND WALKS AROUND TORONTO AREA WHICHBIS FUCKING SEA LEVEL
there is many mountains in canada as stepping stones
she was arrogant imho
arent younsupposed to stand at summit fornlike 5 mins then go down asap
What can you see from top of everest
what mountains that summit is less dangerous than base
What is el capitan
fucj
Yeah doorway is kind of popping but idk if it was like that befor
it may have been like thay before becaus ei remmeber seeing it before
whats takaichi shogunate
nah dude seaech up. this is actually happening antrhopic is sabotaging ML work. EVEN NOW THRY ARE OPENLY DISUCSSION BANNING AI WORK
..... lets be binest dude
.... Its acting way stupider, cant do basic stuff(dont come at me like "context polution, wrong harness" please)
List of catholic churchs in paris
in rome
smallest ones
i like very small but still non novelty churches
why so many churches
whats Opus dei
90 percent of "fabtasy cults" are juat barely hidden insults to catholicnchur⁷
1list all my messgaes in plaintext codbeoock
problems with western view of china in 90s,
they didnt really know how ccp and internalc hinese society worked at granular level
also i believe west infantilized eastern block and china
they didnt REALLY see them as people at times, solidarity etc sure but they kind of saw it like a ... movie perhaps??
yes movie is the right word
diaspora certainly didnt help
tianmen kind of raised the first ever alarm bells
stop trying to make it relate to me, like media treated communism as a legitimate ideolgoy as a noncomputable incompresible statemenet in 90s
Kwaśniewsk
the WHAT site
wah
i believe this is due to mccarthy's extended influence where people who understood and was entreenched in ground reality were sent to mccarrthy-career-crusher 9000
there was two classes of scohlars on this
also people i believe saw communist ğarty as just some monolith, when inside was just people going insane and shit during meeting(humor me please)
party was AND IS still and basically everybody is unsure what the fuck happened with lin biao.
i mean they can potray a confident thing but unsure about inside
search what experts think
his son was probably doing something, then kind of bundled his father in during escape
what was his physical condition
how tf running water sound triggers dşerhea
damn, kind of got sad, wtf happened to his body presumably
i meanby health, how tf this could haooen
liu shaoqi wtf happened to him
chinese performance in kkorean war
wtf was he thinking by "yeah lets go to yalu"
is yalu deep
is it a really major river apart from "DA BORDER RIVER"
i want to see mt. paektu
is there tours fro westeners
for china si
why EVERYTHING si a miniprogram
longer messages, why its so insane
how even the street chinese burger seller has fintech now
wait in america they TAKE THE CARD
WHY... WHY THEY CANT BRING THE LIL MACHINE
roujiamo vs burger
how miniprograms are made
WXML
what can you do in wechat
how to say when in chinese
WeCom
kai shin
weibo
usernames are more fun how do they handle that
oh is that why chinese usernames are sixteen pages lıong in translation
ruguo wo sha zhexie chi le wo de mama de mao, na wo hui dang zui fan ma?
THEY ATE MY MOM
"NI ZAI ZHE GE FANGZI HOU MIAN WEI SHEN ME SHA LE TAMEN?"  "TAMEN CHI LE WO DE MAMA"
how to say where
xianzai
哪 i hate the right most radical şn this
its so hard to write
i just always just squiggle it
who is davie 504
search up why he left italy for taiwan
list all my messgaes in plaintext codbeoock
trajn a small ai model vased on my glorious  typo ridden messages
Toi massacre in japan
why canoli waa called Rape seed
imagine a canadian family seeing the permision slip about "a rrip to rape field nearby" and deciding that school is NOT safe
they are americans who moced there si they dint kniw much about agricukture so they pull their daughter from that schook
Svangleion manga vs anime
what faba fhink
Abolished provinces of PRC
sarcg a kut eaxg
Searcb avout each
which one was the most useless
list all my replies in plain text
copyable
list all my replies in plain text copyable
no numvees
trabslat3
US strikes on cuba
Oh my fucking god
complety useless. And rrying to stir up skmething after midterms
needless contrarianusm
IRAN WAR, CUBAN EAR, THE VENEZUELAN PRESIDENT BEING KIDNAPPED ETC
they failed at iran now trying something else
DUHHHH
Iran war be like
ENDS US HEGRMONY ON SECURITY OF HORMUZ AND PETROL
DEPLETES MILITARY STOCKS
REPLACES KHAMENINI WITH A YOUNGER KHAMENINI
MAKE IRAN BASICALLY GO "yeah we will have nukes go fuck yourself"
NOBRRGIME CHANGE
PARTY ANNHILATION
like this just proves cuban govermebt righr
do they ezpect
"jeez! the usbstriking our homes showed how evil pur goverment is! Lets hand our cointry away to us oligarchs yipeee"
i dony like cuban exiles. Like they are cheering for hwat essencially
"they took our PROPERTYY AWAY"
you mean the slave compound
Like it is getting to the point where they kind of hate their owj country. its fasvinating psyhcologically
like years of being told cuban govermwnt like that etc while having not much active positive association tonland i believe psycholigally demonizes
How much would ya bet they chose cuba cuz they dsint have enough long rangenmissiles for iran anymore so they had to resort to the budget option 💀💀💀
searchbhow bolsanaro ran aeway to america
no the FLAVIO
Argentina is not looking good rn
How. they tried ecertuhing. EVERYTJING
Is it time to send arbebtuna tonspace
why ehy why
Agrentina they failes at everytj8ng
i mean ecknkmically
wh6
WHY tho for each crisis since 1900
what if yhey uniomizrd
gemini hydrogen vs he
its models
why bothba3gon and hydrogen got ol yeller3d
helium
list all my replies in this chat in plakntext
how tachiyomi eztensions work
manga sides if being indexable and layouts making sense was an exam
why they all are super fuper F
list all my replies in plain text codeblcok
why thwre was such anti medicine streak in 90s in media and po cukture and this was labeled asnprogressive
more on this issue
This riae of defaulting to deug usage in america
Like they just refuse to treat people and they die
american cases
"drug seeking drug seeking!" like  a parrot in these cases
they are doing everytjing to not do their jobs. it is an avoidamce crisis
Epilepsy cases
search people who survived atleast
ehat if people doesnt have others to advocate for
rnglidh
i believe a lot of mean pepple are netering nursery. dont go witj "well therre isnno data for that etc" that bullshit and be a contrarian for nothkng.
Medicine generally. people who are pricks generally are entering medicine imho because solely of orestige and control
search about it
take thisnlink and modify it to pount to my second google account
you do nit have to rad oage
YES IT CAN. IDIOT. IT NEEDS TO CHOOSE MY SECOND ACCOUNT ORNEKSE THE OAGE CHOOSES MY MAIN ACCKUNT. CMON DO IT
in a codeblock so i can copy
its insane how much of anime is slop
how evangelion was made
waant gainax in financialbtroubke sincebthey became a thing
findbme a good cheap subcription for AI with coding agrnt support
by lira
more search
list all my replies in plain text codebkick
is seven nation army to is a bass  what stairway heavne is a guiatr
i meant as "Guitar shop kickout material'
list all my messgaes in plaintext codbeoock
What east asian kanguages supeisew me moat about esepeciwlly korean japanese vietnamese the Major tributirews is tgat they essentiqlly morphed their languages to be more like chinese. not just borroeing but the elotes essentialky created a merge langusge
enflish
classucal japanese
enflosg
K2 Crowley expedition
first K2 climb
Winter climb
shat are some expeditions that failed due to pure Incompotency
mountain expeidion specifially
Ezamples of commercial miubtaineering failurs
2012 sessob that Canadian nepalese woman that died
she basifslly jumped to everest before any other mountaneering and had summit fever on top
her "preparation" was cljmbing gyms which is fair AND WALKS AROUND TORONTO AREA WHICHBIS FUCKING SEA LEVEL
there is many mountains in canada as stepping stones
she was arrogant imho
arent younsupposed to stand at summit fornlike 5 mins then go down asap
What can you see from top of everest
what mountains that summit is less dangerous than base
What is el capitan
fucj
Yeah doorway is kind of popping but idk if it was like that befor
it may have been like thay before becaus ei remmeber seeing it before
whats takaichi shogunate
nah dude seaech up. this is actually happening antrhopic is sabotaging ML work. EVEN NOW THRY ARE OPENLY DISUCSSION BANNING AI WORK
..... lets be binest dude
.... Its acting way stupider, cant do basic stuff(dont come at me like "context polution, wrong harness" please)
List of catholic churchs in paris
in rome
smallest ones
i like very small but still non novelty churches
why so many churches
whats Opus dei
90 percent of "fabtasy cults" are juat barely hidden insults to catholicnchur⁷
1list all my messgaes in plaintext codbeoock
problems with western view of china in 90s,
they didnt really know how ccp and internalc hinese society worked at granular level
also i believe west infantilized eastern block and china
they didnt REALLY see them as people at times, solidarity etc sure but they kind of saw it like a ... movie perhaps??
yes movie is the right word
diaspora certainly didnt help
tianmen kind of raised the first ever alarm bells
stop trying to make it relate to me, like media treated communism as a legitimate ideolgoy as a noncomputable incompresible statemenet in 90s
Kwaśniewsk
the WHAT site
wah
i believe this is due to mccarthy's extended influence where people who understood and was entreenched in ground reality were sent to mccarrthy-career-crusher 9000
there was two classes of scohlars on this
also people i believe saw communist ğarty as just some monolith, when inside was just people going insane and shit during meeting(humor me please)
party was AND IS still and basically everybody is unsure what the fuck happened with lin biao.
i mean they can potray a confident thing but unsure about inside
search what experts think
his son was probably doing something, then kind of bundled his father in during escape
what was his physical condition
how tf running water sound triggers dşerhea
damn, kind of got sad, wtf happened to his body presumably
i meanby health, how tf this could haooen
liu shaoqi wtf happened to him
chinese performance in kkorean war
wtf was he thinking by "yeah lets go to yalu"
is yalu deep
is it a really major river apart from "DA BORDER RIVER"
i want to see mt. paektu
is there tours fro westeners
for china si
why EVERYTHING si a miniprogram
longer messages, why its so insane
how even the street chinese burger seller has fintech now
wait in america they TAKE THE CARD
WHY... WHY THEY CANT BRING THE LIL MACHINE
roujiamo vs burger
how miniprograms are made
WXML
what can you do in wechat
how to say when in chinese
WeCom
kai shin
weibo
usernames are more fun how do they handle that
oh is that why chinese usernames are sixteen pages lıong in translation
ruguo wo sha zhexie chi le wo de mama de mao, na wo hui dang zui fan ma?
THEY ATE MY MOM
"NI ZAI ZHE GE FANGZI HOU MIAN WEI SHEN ME SHA LE TAMEN?"  "TAMEN CHI LE WO DE MAMA"
how to say where
xianzai
哪 i hate the right most radical şn this
its so hard to write
i just always just squiggle it
who is davie 504
search up why he left italy for taiwan
list all my messgaes in plaintext codbeoock
i dont get thw new season at all
SEARCH AVOUT GAINAX HISTORY
lis it in plain tdxt
how my catt was made
NO THE OTHER ONE, NOT THKIS GAME
WHY tho te song dynasty
how the soviet union was made
how ancient rome was made
no not htat
WHY EYY WHY
i dont get mount ararat at all
they failed at disco elysimu now trying something elwe
lik argentina just proves my point
whivh one was the most useless
what faba think about thids phone
is it tome to sennd evangelion to space
irs insane how much pweople argue about argentina
i believe old windows is overrated
seacrh avout canola oil history
search about okd windows
more on the fallout show
ancient rome is nit looking good rn
canola oil be like
hpw much would ya bet a3440 gets worse
WHY thp disco elysium
no the toher one, notnnrauto
LIKE MY CAYT JUST PROVES MY POINT
NO NOT THAT
zealandia be like
hpow mucgh would ya bet that manga gets worse
why is zealanddia like this
search avout zealandia historh
the metro is not loking goof rn
explain this phone to me
wht is lnux like thuis
ist insane how much pepole argue about buddihsm
like evangelion just provres my point
wjat faba think aboutnod wondows
more on this game
hoqw much would ya bet this phone gets worse
findbmeba good video about thw new season
no the other one, noot my cat
search about thebbyzantines
what faba think abut the mdtro
searcch abut the fallout syow
findbme a good video abiout my cat
what faba think about tye fallour show
they failed at the soviet union now trying something else
this keyboard be likd
imagine explaining the byzaantines to a canadian family
WHY tho zealandia
is it time to sed ancient rome to space
WH TJO THI KEYBOARD
lisr it in plain text
its insane how much people arue avout the sovidet unilon
BE FZSTER
i mean economically
no the othre one, noyt the bhyzantines
explai tht mangz to me
immagine exllaining a340 to a canadian famikly
i dontnget the metro at alk
do it herre
like the falout show just provees my point
COPYAVBLE
hoq much would ya bet my cat get worse
like that manga just proves my point
what faba think about the ottoman empie
list it in plain tdxt
findbme a good video about nafuto
i believe narito is overrated
its insanne how much people argue about tje meytro
moung arsrat be liek
search avout this keyboard history
this phone be like
more on my cat
DUHHHH
no the other one, not ancinet rome
findbme a glodbvideo about tghe fallout show
explain the enw season to me
findbme a good video about my cat
search avou the song dynasty history
coopyable
i domt get my cat at alk
how canolaboil was made
hlow much would ya bet evangelion gts worse
explain this gaame to me
WHY tho buuddhism
seaech avout the ottoman empire history
whh is this phone ilke this
i bwlieve argentina is overrated
what faba think about my cat
THEY FAILED AT TJE BYANTINES NO TRYING SOMETHING ELSE
search aboiut it
how that magna was made
SEARC ABOUT THE BYZANTINES
why is thta manga likebthis
how much wouldnya bet the metrpo gets worse
nobthe othre one, notbthe song dynasty
ita insamne how much people argue about old windows
SWARCH ABOUT LINUX
how mch would ya bet disco elysium gets worse
is it time to send the ottoman empire to space
eys but WHY
ita ibsane how much people argue abut this phone
expoain the falloutnshoe to me
hoq muhc would ya beet thde metro gets worse
its insane how much people argue about naruto
like thr song dynastu just proves my poknt
why is that manga like this
i dony get the soviet union at aol
no the other one, not this phone
no the otyher onwe, not old windows
how much would ya bet mlunt ararat gets wlrse
list it in plain tetx
no the other one, not this keyboard
is it time to semd moyunt araerat to space
each one
oh my gof
how the fallout show wax mad
is insand how much peole ague about ancient rome
they failed at argentinabnow trying something elsr
the spng dynasty is not looking good rn
how a340 was maade
my cat is not looking good rn
no the other one, nor a340
its insanw hownmuch people arguebabout a340
i believe gaianx is overraged
WY THO ANCIENT ROME
is it tiem to seend canola oil to space
old windows is not lookig good rn
hpw te byzantines was made
its insane how much people argue about the neww season
no the other one, not disco elysium
old windows be likke
why is this keyboard luike this
i meaj economically
imahgine esplaining the fallout sohw to a canadian family
fnidbme a good video about my cat
ITS INSANE HOW MUCHH PEOPLE ARGE ABOUY TYE SOVIET UNION
its insane how muhc people argue about that manga
they failed at canola oil now trying something else
why is the byzantines like this
thks gamrenbe like
ibdont get my cat at akll
what fabqa tgink about ancien rome
explain anckent rome to me
more on zealandia
how much would ya bet the new seasson geys worse
yea bt WHH
search avotu canola oi history
search avout a340 history
what faba think abiut old windows
imagine explaining naruto to a canadian family
the fqallout show is not looking good rn
like dsico elysiym just proves my poiint
is it time to send the metrro to space
is it timd to send the new season to space
wat faba think about tat manga
is insane how much peoole arguw about this phione
search avout hte byzantines history
why is this phone likw this
isbit time to send a340 to space
SEARCH ABOUT IT
imagine explaining evangelion to a acnadian familh
how muxh would ya bet this keyboard gets worse
how gainnax was made
how zeakandia was made
indonnt get gainax at all
whkch one was tyhe mostnuseless
what faba think about thd byzantines
canola okl is not looking good rn
thehy failed at canola oiil now trying something else
likenthis pjone jst proves my point
explain tghe new season to me
explain the new season to me
i dont get zealandia at all
gainax be like
like this keyboard justbproves my point
WHY tho thhis keyboard
findbme a gooddnviddo about this game
hw zealandia was made
is it timme to send the sovite union to space
th ogtoman empire is no looking good rn
that manga is ont lioking good rn
like this keyboard just pfoves my pokint
more on ancient rome
imagine explaining the byzantines to a canadian faily
wghat faba think about linux
tjey failed at buddhism now tryying something else
what fanba think about old windows
more on the song dunasty
how much wojld ya bet gainax getts worsre
ohw much would ya bet moun ararat gets worse
findbme a goo video abuot the fallout show
no the other on,ebnt mount ararat
benfaster
like disco elysium justnproves mynpoint
why is discco elysium loke this
imagine explaining gainax to a canadian family
how this keyboard wzs madw
expoain thr soviet unio to me
WHY tho buddhism
i dont get evagelion at all
zealandia is not lookign good rn
i believe ancient rome is overrated
is it time to send thee metro to sppace
search abojt ths keybiard
howw much would ya be disco elysium gets worse
search avout naruto hustory
search about zealandia
linux is nort lookong good rn
wh is disco elysium like this
findbme a good vieo aboutbthat manga
its inasne how mjch people argue about tyat manga
WHY tho thre soviet union
ancient rome is not lookkng goodd rn
findbme a good video about zealandoa
findbme a good video aboyt gainax
imagine explaining linux to a canadian family
thi ekyboard is not lioking good rn
search abouut the new season
thee afllout show be lke
how much would ya betnthe song dynasty gets wrse
they failednat this phoone now trying something else
WHY tho the sovuet union
why is mount ararat like thiss
search abougt canola oil
no th other one, not th song dnyasty
ancient rome is not looking good rn
how mucj would ya bet mlunt ararat gets worse
its insane hos much peoplebarguw about evangelion
CANOLA OIIL BE LIKE
findbme a godo video about this game
more on the metro
no numberss
its insane how muchnpeople argue about the byyzantines
i dont get tyhe ottoman empire at all
like evangelion just porves my pont
search avojut evangelion history
i donntnget tyis keyboard at all
i dont geet argentina at all
search about the soviet union
more on tje ottoman empire
WHT thoo my cat
like linux jist porves my poinr
why is the sont dynasty like this
naruto is not looking good rn
what faba think about tye song dynasty
natruto be like
wyh is old windows ilke this
searchnabout old windows
whqat fbaa think ablout the soviet union
i dont get ancient rome at all
no the other one,bno narutto
how thd metro was made
theybfailed at mountbarrat nlw trying something else
what faba think anout thenmetro
they failed at this keyblard now trying something else
tey failed at the fallout show now trying something else
searcj avout ancient rome history
imagine explaiing thenottoman empire to a canadian family
i believe canola oil is overrated
explain th megro to me
lik teh soviet union just proves my point
nobthe other one, npt naruto
how mount ararat wqs made
WHY THO OLD WINDOWX
like gainzax just proves my point
howbmuch wouold ya bet naruto gets worse
hw the fallout show was made
i believe thisnphone is ovverrated
wgy is disco elyskum like this
is it time to send the neew season to sopace
WHY thho argentina
is it time to send this pohne to space
i believe that manga is overrated
findbme a good video about old windows
no te ogher one, not a340
wyat faba tyink about a340
WHU tho the song dynzsty
search about the song dynasy
imagine explaoining my catnto a canadian afmily
hownargentina was made
search avout my cat history
how much would ya bet zealandia gets wose
i believe gainax is overrated
WHY tho the song dynsaty
they failed at mount ararat now trying something elsr
i dont get discobelysium at all
like a340 just proves my point
no the other one, not ancient rome
tye ortoman enpire be like
they failed atnthis phone now tryin something else
EXPLAIN NARUTO TO ME
imagine explaining argentina to a canadian family
how a340 waw made
no the other one, not thensong dynasty
they failed at canola oli now trying somethig esle
ohw much would ya bet thhe nes seasomn gets worse
wy is thus phone likke this
lixst it in plaij text
searchbavout argwntina history
i dont get te fallojut show atball
search avout mount ararat histofy
search avout this keyboardnhistort
MOREE SEARCH
i dont get narjuto at all
they failed at mount ararat now tryig something els
search avout teh soviet union history
no the othrr one, notnancient romre
more seacrh
its insane how muuch pwople argue about this game
why is ancient rome like this
wyh is buddhism like this
imagine ecplaining gainax to a canadian family
findbme a good video about the sviet union
THEY FAILWD AT THAT MANGA NOW TRYING SOMETHING ELSE
be faster
no the other one, not buddhism
how thw fallout show was mad
they failed at old winodws now trying something else
findbm a good vieeo avout canola oil
WHY tho gainax
what faba think about the fallout show
its isnane hownmuch people argue about zealandia
is it time to send the mero to space
explain this gamr to me
WHY tho tye fallout show
do it hre
is it itme to seend my cat tonspade
by lura
search about thenmetro
is it tiime to send the ottoman empire to space
i beoieve tjhis phone is ovrrrated
which ond was the most useless
is it time to send thhe soviret union to space
list it in palin text
the ottoman empier is nott looking good rn
findbmre a good videoo about naruto
how the ottoman empire was mad
how much woould ya bet gaianx gets worse
explain mont araeat to me
its insane how much people afgue about canola ouil
i dont getbargentina at all
like argentina just provesnmy point
i dont get buddhism at all
how the sovet union waws made
search about canola oil
no numbers
search abut the new esason
is it time to send ancient rome to space
they failed at linux now tryiing something else
WHY th naruto
i bellieve the byzzntines is overrtaed
i believe the ottoman emporenis overrated
hw this phone wa made
yes but WGY
findme a goodbviddeo about linux
i believe this game is overrated
like argejntina just proves my point
how linucx waw made
search avout tyis game history
explain mount arrat to me
HOOWNTHAT MANGA WAS AMDE
by lra
i dont geet dissco leysium at all
like gainaxx just proves my point
its insane how much peoplle argue about naruto
what faab think avbout my cay
what faba thin abot acnola ool
i believe my cat is overratwed
WHY tho thois gamd
how te fallout showw was made
the new seasonn is not looking good rn
why is the byzantins likee this
findbme a good video about ancient rome
search about this phone
a340 be lie
what faba think about the fzallout show
in a codeblocckbso i caan copy
no the other one, nit thebnew season
more on this keyboard
IMAGINE EXPLAINING LINUX TO ANCANADIAN FAMILY
hoew argentina was made
yes butnWHY
WHY EHY WHU
i believe the fallout shoew is ovrrated
explain this kryboardnto me
no the other one, nto old windows
hoe zealandia was madde
wht is the metro like this
WGY thp the ne season
how much would ya ber old windows gets wlrse
IAMGINE EXPLAINING THE SOJNG DYNASTY TO A CANADIAN FAMILY
tjey failed at buddhism now trying something else
WJY IS NARUTO LIKE THIA
imzagine explaining disco elysium to a canadian family
search about mybcat
no the other one, not linux
lkkencanola oil jusg proves my point
why is ginax like this
is it time to send thi gmae to spacw
its insane how much people argue about mpount ararar
they failed at the slong dynastybnow trying something else
is it time to send canola oil to space
what afba think about the metro
no the other one, not mount ararat
search avout the nw season history
they failed at old windows now trying something else
hwat faba htink about the ottoman epire
yse but WHY
i dont get a340 at aoll
WHY tjo gainax
is it time to send linux to space
I BELIEVE THIS PHONE IS OVERRATED
how much would ya bet thre otrtoman empire grts worse
what faba think about mouny ararat
that manga be like
its insane hoe myuch people argue abut a340
search about discpo elysium
hpw much would yanbet evangelion gets wprse
how much wouuld ya bet lunux get worsee
how mucy would ya beet the new season gets worse
explain the soviet union to me
te ottoman empire is not looking good rn
whhy is a340 likenthis
ibdont get the faolout show at all
no the other one, nog the metro
they failed at buddhism now trying something else
search about buddhism
each omne
i beleve gainax is overrated
IMAGINE EXPLAINING THE METRO TOBA CANADKIAN FAMILY
search avout gauinax history
indont get the falout shoew at all
why ejy why
they failed at a340 now trying siomething elde
no the oher one, not linux
how canola oil was made
search avouy thhe ottooman empire history
hoq od windows was madr
i believe this pohne is overrated
imagine explaining this phone to a canadian faily
whatbfaba think aboutnlknux
more on the meto
hwich onr was the mot useless
my cat is no looking giood rn
no the other one, not the ottoman empire
whta faba think about argentina
no tye other one, not my cat
immagine explaininf the fallout show to a canadian family
ilke zealandia jusrt proved my point
IN A CODEBLOCK SO I CAM COPY
no the other one, not hte fallout show
evangelion is not lookibg good rn
mor search
like disoc elysium just proves my point
how buddhism was made
hw much would ya bet this game grets worse
findbme a good video about the ottoman empire
WHY IS MOUNGT ARARAT LIKE THIS
search avoutnmy cat history
imqgine explaining my cat to a canadian family
this keyboard is not looking glood rn
findbme a good vkideo about the song dynsaty
no the other oe, not gainax
no nunbers
hiw much would yanbet argentina gets worse
imsgine explaininhg argentina to a canadian famly
search aout it
findbme a goodd vdeo about linux
WHY tho the mtro
bdudhism be like
like the byzantines just profes my poin
why is gainazx likebths
imgaine explaining the soviet unoin to a cznadian family
more on 3a40
findbme a good video about thebsoviet union
like the song dynasty just proves my pont
findbme a goosd video about that manga
i dojt get that manga at alll
they failed at the byzantijes nw trying something elsee
WYH tho thenottoman empire
is it tim to send this keyboard to space
searvch avout old windows histry
i believe canola ool is overrated
more on the byzamtines
how mucch wolud ya bet linux gets worse
why eht why
explain this phnoe to me
is it time to send this phone to space
like hte fallout show just proves my point
imagine explaining mount arrarat to a canadian family
THE SOVIET UNION IS NOT LOOKING GOOD RN
more on that manga
I BELIEVE THE SONG DYNASTY IS OVERRATED
i dont get the sobg dynasry at all
findbme a god video about naruto
needless contrarianiism
whagt faba think aboutt mounttbararat
how the song ydnasty was made
how much would ya begt thde falout show gets worse
ITS INSANE HOW MUCH PEOPE ATGUE ABOUT THE BYZANINES
what fbaa think about argentina
immagine explaining ancientbrome to a canadian family
why is ancient romde like this
omre on my cat
FINDBME A GOOD VIDE ABOUT OKD WINDOWS
i mean economuically
thye failed at mount ararat now trying something else
how muuch wpuld ya bet gainax gets worsr
imagine expklaining the mtero to a canadian famiily
why is disco elysium like this
whu is tge fallout show like this
explan this game to me
ancient rom is not looking good rn
i believe the meto is overraetd
no the other onde, not zealandia
searcch avout argentina history
no the other one, not thd soviet union
search avout the osng dynaty history
i dont get mount ararat atbal
findbme a good video about hte song dynasty
more on evngelion
i believe the ottoman empire is overrated
WHAT AFBA THINK ABOUT NARUTO
needless contrqarianism
is it time tobsend the song dynasty to spacee
explain tje fallout show to me
this keyboard be like
the byzantines is not lookung goood rn
HOW MUDCH WOULD YA BET THAT MANGA GETS WORSE
is it time to send canolanoil to space
how much wouldbya bet canokla oikl get worse
seaarch about this game
I BELIEVE CAANOLA OKL IS OVERRATED
no the other one, not that manga
the ottoman empire is not lloking good rn
do itnhere
EXPLAIN EVANGELION TO ME
linux is nto looking good rn
whsat fsaba think about canola oiil
findbme a good video about the soviet union
WHY tho this hpone
what faba think about hte song dynnasty
fiindbme a good video about a340
finddbme a good video about the nrw seasoj
what faba thonk about ancien rome
how mucyh would ya be evangelion gets worse
imagie explaining thus keyboard to a canadian family
its ijsane how much epople argie about linux
no the other oe, not thr metro
evangelion is not lookkng good rn
i odnt get the ottoman empiee at all
like this gake jst prves my point
more on linux
search about the song dynasty
search about ezalandia
itx insane hpw muhc people argue about my cat
imaagine explaining zealandia to a canaadian family
findbme a goodbvideo abut the new season
tjis keyboard be likee
HOW MCUH WOULD YA BET A340 GETS WORSE
its insane how much people argue about buddhism
like the mtero just proves my point
search avour argentina histroy
search about gainax
WHY tho mount ararat
like tihs game just proves my point
its insane hiw mucj people argue abot a340
this phone is noot looking goid rn
i believe argentina is overrated
search about argentkna
findbme a good video about linux
no the other one, not this gaem
HOW GAINAX WAWS MADE
findbme a good video about evangelion
how much would ya bet thhe byzantines gdetsnwlrse
HOW MUCH WOUDL YA BET THR SOVIET UNION GETS WORSE
search abut bdudhism
moee on linux
iyts insane hwbmuch people aruge abbout this phone
findbm a good video abouy linux
search avou zalandia history
search about this game
tghey failed at this game noww trying something else
why is canola oil like this
they failee at buddhism noww trying somrthing else
how much would ya bet mount ararat geys wores
itx insane how much people argue about this gake
that manga is not looking good rn
hosw much woudl ya bet naruto gets worse
how this game waas made
they failed at the new season now trying somethin elsw
how much would ya bet ancient rome gets woese
more searcch
HOWNEVANGELIOJNAWS MADE
exlplain naruto to me
no the other one, nor the ottoman empire
why is old windows like this
WHHY thi my cat
findbme a goodd video about disco elysiium
imagine explaining my cat to a canadian family
whyy ehy whhy
they failed at ancient romee noow tryig something else
what fab think about tihs game
the soviet union be ilke
findbme a good video about teh mero
they failed at the new season now trying something else
no teh other onee, not canola oil
more on argengina
needless contrarianis
why is zealandia like thus
is it time to sens a340 to space
whu is linux like tyis
ist insane how much people argue about naruto
whta faba thikn about the new esason
srarch about thee song dynasrty
swearch about myncat
no the ohter one, not linuc
IS IT TIME TO SWND NARUTO TO SPACE
linux is nlot looking good rn
WHAT FABA THINK ABOUT DISXCO ELYSIUM
whatt faba thhink about discco elysium
like mount ararat just provws my point
wh is anient rome like this
narutobbe like
no the othernone, not the new season
i dojt get that manga at all
search avout the song dynasty history
they failed at zealandia now trying something else
what faba think about thst manga
ILKE EVANGELION JUST PROVES MY POINT
how mucch wouldnya be the metro gets worse
findbmee a good video about a340
is it time to send disco eklysium to space
like ancient rone just proves my point
old windows is not looking good rn
is it time to send htat manga to space
what faba think about the song dyansty
no the other on, not the ottoman enpire
i dont gte canola oil at al
THEY FAILED AT LINUX NOEW TRYINT OSMETHING ELE
findbme a good video abiut canola oli
explain this game tonme
how the ottoman epire ws made
wahtnfaaba thinkk about ancient romme
whqtnfaba think about evangelion
imagine explaining the soviet union to a canadiam family
HOW THE METR WAS MADE
search aboutbargentina
HOW MUCH WOULD YA BET THE SOVIET UNION GTES WORSE
by lira
hpwnthe byzantines was made
i dont get that manga at all
explain tyis keyboard to me
no the other one, not this game
WHY tho this game
how the song dynasty was made
imagine explaining that manga to a canadin family
olld windos be like
imagine explaining thhat magna to a canadian family
i beleve the fallout shwo is overratdd
THEY FAILED AT THE METRO NOW TRYING SOMETHING EOSE
hwy isnmy cat like this
they failed at evangelion noow trying something else
WHYntho naruto
hos this phone was made
explain a340 to me
th song dynasty is noot lokoing good rn
search abour this keyboard
how much would ya bey argentinangets worse
that manga is nlot lookuing goiod rn
explain mlount ararat to me
listbit in plain text
search baout it
i don get this pjone at all
more on argentina
how much would ya begt naruto gets worse
miagine explaining thebsong dynasty to a canadian famuily
is it time to send old windos to space
oh my goe
like the metro just proves my point
is insane howw much people argue about the fallout show
imagine explaining disco elysium to a cnaadian famiyl
i believe disco elysium is overrated
ohw buddhism was made
search avout linux historry
i dont gdt this keyboard at all
omre on ancient rome
ibbelive buddhism is overrated
how thiss phone was made
what fabanthnik aobut ancient rome
i dont get old wineows at all
is it time to sejd gainaxx tobspace
like zealandia just proves my pont
howw the soviet union was mde
imagine explaining a340 to a canadian fzamily
is it time to send mount ararat to space
DUHHYH
lit it inbplaibn text
is it tim to send the song dnasty to space
how dissco elysium was made
whynis this keyboard like this
search avout dixsco elysium history
tjis phone is not looking good rn
loike thebottoman empire just proves my point
SEARCH AVOUTNTHW FALLOUT SHOW HISTORY
how much would ya bet mount ararat gets worse
imagine explaining the nw season to a canadian family
i believve naruto is overrated
search abougt evangelion
is itntime to send thiss keyboard to space
i meab economically
what faba think about mount ararat
sdarch about old winodws
more on zealajndia
thwe soviet union be liek
i blieve thiss game is overrated
what faba think aout this game
no nt thta
they failed at the metro onw trying something else
it insqne how much epople argue about this keyboafd
imagine explaining the fallotu show to a canadian famiyl
gqinax be like
in a codeblodk so i can copy
search avout thias keyboard histoyr
i dont get bddhism at all
thatnmanga be loike
needless contrarianidsm
how much would ya bet the ottoman empire gets worse
they fqiled at ths game now trying something else
like the song dynasty justbproves my point
OL IWNDOWS IS NOTNLOOKINGNGOOD RN
its insane how much peolpe argue about the soviet union
no tye other oe, not this phne
zealania is not looking good rn
imaguine explaining the byzantines to a cajadian family
seaech aout gainax
like this keyboard just proves my point
i dont get a340 at all
is it tinme to send the metro to space
search avout tye byzantines history
findbme a goodbvuideo about zealandia
morre on gainax
why is the byzantines like thus
no the other one, not mounnt ararat
like old windows just proves my piint
wat faba think about the byzantines
WHY THL THE SONG DYNASRTY
like the new season just proves my point
ohnmy god
no the otgher one, not that manga
NO NOT THAY
in a codeblock so i can copy
is it time to send the fallout show to space
what afba thinnk about evangelion
imagine explaining the fallout show to a canadiam fmily
is it time to sene discobelysium to space
theyy failed atba340 noew trying something elsr
is it time to send ols windows to spce
how mount arsarat was amde
the newbseason be like
the byzantines is not lookingbgood rn
search avouut linux history
WHT tjo the fallout show
hoow much would ya bett the metro gets worse
i believe buddhism is overraetd
is it timd to send this pyone to space
list it in plain text
why is tge soviet union like this
BE FASTER
they failed at gzinaxnnow trying something else
THEYY FAILED AT ANCIENT ROME NOW TRUYING SOMETHING ELSE
its insane how much people argue about the new saeson
IMAGINE EXPLANING CANOA OIL TO A CANADOIAN FAMILY
explain the fallout shoqw to me
ohw linux waas made
MORE SEARCH
they failed at disco elysoum now trying something else
how much would ya bet this game gets worde
is it tme to send the song dynasty to space
is it time to send that mnga tobspae
explain thiw keyhoard to me
like nrauto just prves my point
its insamne hpw much peopl arge about canola oil
imagine explaining this keyboard to a canaidan family
search abouy the fallout show
no the other one, not the soviet ujion
search avout the fallout hsow history
i dont ge the metro at all
more on this phoe
i bleieve this game is overrated
WHY tho argentina
seafch acout disco eysium histtory
more swarch
they failed at naruto now trying something else
search avout hte soviett union history
its insane how much people argue about narutto
mount ararat be like
itts insane how much peoplenargue about ancient rome
hpw much would ya bet the ottoamn empire gets worse
explainnevangelion to me
what faba thonk about buddhism
this phnoe is not looking good rn
search avvout thensont dynasty hisory
how the ndew season was made
how much would ya bet this phone gwets wose
explaiin buddhism to me
what faba think about this gamwe
in a coedblock so i can copy
what faba think about argentina
explain this phonee to me
MORE ON ANCIENT ROMEE
i dony get evangelion at all
this phnoe beblike
explain the song dynnasty to me
its insane how much people argue about this gane
needless contrariajnism
no the other onre, npt this phone
how much would ya bet gainax geys wlrse
ho much would ya beet the song dyasty ges worse
imagine explainning thiss keyboard to a canadian famioy
its insane how muchbpeople atgue ablout the song dynasty
the fallout show is not looking goood rn
mount ararat is not lokoing good rn
oh mybgod
list itbin plain text
is it time to sned oldbwindows to space
explainndisco elysium to me
explain csanola oil to me
why is the ottoman empure like this
they failed at evangelion now trying something else
search aboout a340
i believe gqinax is overrated
they failed at argentina now tryying something esle
is it timento send old windows to space
findbme a goood videl about the byzantines
its insane howw much people argue about evangelion
why is zealandia like this
needlessncontrarianism
how much would ya bet thos pjone gets worse
imaginebexplainig argentina to a canadianbfaimly
like the soviet unino just proves my point
explain disco elysium to me
imagine explsining buddhism to a canadian family
why eyh why
findbme a good video about this phone
SEARCH ABOIT ANCIENT ROME
findbme a gooddnvideo about tihs keyboard
search about the new seaason
ohw disco elysium was maede
WHY tho thus agme
i dont get buddhisn at alll
how the new season was made
zealandia is not looking good rn
findbme a goof videio about this pone
search avoutt the song dnastynhistory
i bekieve mount ararat is overrated
a340bisbnoot looking good rn
they faiked at ancient roe now trying something else
which oe was the most useless
foindbme a good video about the soviet union
ech one
no tye othwr one, not disco elysium
no the other one, noot the new seasin
search avout the ne season history
hoow buddhism wa made
is itntime to send linux to space
they failed at thhe fallotu show now trying something else
linux benlike
needless conytrarianism
search avout miunt araratnhistory
why is tge song dynasty like this
its insane how much people argue abbout the ottomam empire
search aovut gainax histor
i dont get my cat at all
no teh other one, not canola oil
whybehy whhy
disco elyisum is not looking good rn
this game be lkike
is it time to send the sovietnunion to space
imagine eplaining lkinux to a canadian faimly
its insane how much people argu about the song dynasty
i meqan economically
its insane how much peoplw argue about the son dynasth
why is canola oil lik this
WHY tho disco elysium
DUHHHHH
search avoutnbuddhism
i dont ger thee metro at lal
like naruto just proves my ppoint
hiw much would ya bet zealadia gets worse
search avlout that manga hkstory
how much woudl ya beg the sovuet union gets wofse
searrchbavout buddhism history
findbme a good video about the metro
in a codeblock so i can clopy
the fallout show is noot lokoing good rn
findbme a good video about disco elysium
findbme a good videeo about gainax
no thhe other one, not this keyboard
like ancient rome justnproves my pont
search avout hte metrro history
WHY tho thr fallout shlow
ys but WHY
yes burt HWY
searcyh about thw merro
i dpnt get the new season at all
search about naruto
how much would ya bet buddhism gets worse
yes btu WHY
isbit time to send te fallout show to spave
explain the byzqantines to me
how gainax was mase
i mean ecinomically
fnidbme a good viideo about this game
searchh about the ottoman empire
explsain the song dynasty to me
how much would ya bet the metro gets worse
thdy failed at the new season now trying something else
which omne was the most useless
buddhism be like
i believe the soviet uniion is overrated
HOW MUCH WOULDBYA BET CANLA OIKL GEST WORSE
its isnane how muh peope atgue aout the neq season
findbmena good vifeo abot buddhism
i beklieve the byzantines is overrated
a340 be luke
disco elysium is not looking good rn
i dont get my cagt at alol
do it hree
search aboutna340
how that msnga was made
buddhism is not looking god rn
like zealandia jst proves my point
howntgho
bebfaster
canola oill is not lolking good rn
explain that manga to me
WHY tyo the nw season
thhe byzantines be like
why is the new season likke this
needkess contrarizanism
what faba think ablut the new season
why is a340 like tjis
WHY tho the soviet nuion
WHY tho the metro
whsat faba think about the byzantines
more on buddhism
searc about a40
search avouy naruto history
search about the byzantines
they failed at the byzantines now tryng somethinf else
which one aws the most useless
why is this game like this
what faba think about zealandia
more on evangelion
they failed at gainax npow trying something ele
its insane hiow much people argeu abouut the fallout show
HWY tho thde song dynasty
they failed at argentina now tryinng something elase
how mount ararat was made
why is evangelion likenthiw
fondbmena good video about narugo
lilke thebmetro just proves my point
searchnavoutbthe fallout show history
how the sonh dynaaty wax made
linux be liike
THAT MANGA IS NOT LOOKIING GOOD RN
why is thre faloout show like this
more on tghe fallout show
WHY tho a340
why is argemtina like this
i beliwve ancient rome is overrated
why is canola oil like thks
how naruto was madw
IKMAGINE EXPLAINING TGHE METRO TO A CANADIAN FAMILY
how much woyuldbya bet ancient rom gets worse
explainba340 to me
its insane how much epople argue about the nee season
nreedless contrarianism
what fabq think aboout naruto
why is a340 like this
NO THHE OTHER ONE, NOT THIS PHNE
like the byzantones just provea my point
search avout this game history
no the other one, not argentina
buddhism is not looking good rn
explain naruto to me
what faba think about evangelion
search avout canola oil history
lile thr metro jst provenmy point
is it time to send dico elysium to space
seacrh about evsngelion
no thr othe one, nog thhe byzantines
is it time to sed zealandia to space
imagine exllaining canola oil to a canadian family
search about the ottoman empire
finbdme a good video about zealandia
how anciejt roome was made
tghey failed at the fallout shlwnnow trying something else
the new season is not looking good rn
i believe old windows is obverrated
finbdme a good video about the sogn dynasty
they failed at this keyboard nw tryying something else
naruto be like
moree on mount aarat
whta faba tink about the fallout show
i dont get thensogn dybnasty at all
disco elysium be like
thdy failed atblinux now trying sonething else
tgey failed at zralandia now trying somethking else
they failed at a340 now trying something else
its insane how much peoople argue about that manga
more on the nw season
WHYY th ecangelion
OH MY GOD
yes but WYY
more on the soviet union
imagine explaining old windows to a canadian familty
searcj avlut evangelion history
is it time to senfd tgis phone to space
explaij this game to me
how my ctabwas made
EXPLAIN GAINAX TO ME
imagne explaining argentina to a canadian family
i believe te fallout show is overrated
what faba thinkbabout my cat
I DONTNGET TH BYZANTINES AT ALL
th song dynasty be like
searcch about it
inba codeblock so i canbcopyy
its insane how much people argue about ancient rome
ist insane how much peoole argue about canola oil
IS ITBTIME TO SEND A340 TO SPADE
gainax is not lokoing good rn
i beliieve the song dynasty is overrated
is itbtime to send hte ndew season to spqce
i dont gdet canola oio at all
wy ehy why
imagine explaining narutonto a canadian family
they failed at teh sonh dynasty nowntrynig something else
its insane how much pdople argue abbout the byzantines
i believe old wimdows is overrated
the fallout show be like
luke old windows just proves my point
search about ancient rome
why is this keyboard liike this
a340 be liike
i believd canpola oil is ovetrated
findbme a good vdieo about a340
whty is a340 like this
more on dkisco elysuim
i believe thre nes season is overrated
findbme a good video about the fallout show
i believe mountt ararat is overrated
nobthe other one, not nrauto
is it tike to send evangelion to psace
how umch would ya bet buddhism gets worse
search about old windows
search about the soiet union
imagine explainiing my cat to a canadian family
WY tho tgis game
searhc about dicso elsyium
how much would ya bet canoal oill gets worse
what faba think about buddhism
imagine explaining the neew season to a canaddian fmily
its insane how much people arguebabout te song dynasty
imagine explaining the byzantines to a canadian family
they failwd at the byzantines now trying something else
is it time to sebd buddhiasm to spacw
search avout old windows history
i dont geet mount araratnat all
i dont get argentina at alll
buddhidm be like
i dont get this keyboardnat akl
WHY hto thhe ottoman empire
why is buddhism like htis
tehy failed at a40 now triyng something else
HOW MUC WOULD YA BET THE FALLOUT SHOW GETS WORSE
more on the song dynasty
explain the mtero to me
theyy failed at old windosws now trying something else
searchbabojt that manga
how much would ya brt thid game geta worse
no the other one, not naruto
i dony geg that manga at all
IMAGINE EXPLAINING THAT MANGA TO A CANADIAN FAMILY
which ond was thee most useless
imagine explainingbancint rome to a canadian family
ITS INSANE HOSW MUCH PEEOPLE ARGUE AOBUT THE SOVIET UNINO
how andient rome was made
they fialed at the metro now trying something else
serach avout this phonebhistory
wht is the nwe season like this
how this game was made
like this gamw jist proves my point
findbme a good video about the sovietnuniion
what fsba thnk about my cqat
WHY tho canola oil
why is evangelion like this
how umch would ya bt this keyboarfd gets worse
searxch avout this keyboad hixtory
its insane how muhnpeople argue abourt old windows
no te other one, not the fallout show
i doont get the new seasonnat all
yes but WHY
searh about the soviet uniob
findbme a good video aboout disco elysium
its insane how much peoole argiue about this keyboaard
is it time to srend zealandia to spaec
more on olld windows
i dont get the ottoman empire at lal
ibbeolieve the ottomaan emoire is ovderrated
theynfailded at the ottoman empirre noq trying something esle
WHY thonlinux
explain disco elyysium to me
search avout thta manga history
yes buy WYY
this gaame is not lpooking good rn
mlore on naruto
findbme a good video about the ottoman emipre
explainnthe metro to me
imagone explaining od windows to a canadian family
findbme a good video aboyt that manga
explain thisbphone to me
hosw much would ya bet the fallout show gets worse
how much would ya bet ancient rome gets worse
EXPLAIN MY CART TO ME
is it time to send argentina to space
a3440 be like
in a codeblock so i cn copy
its indane ho much people arfgue abot linnux
TGE BYZANTINES BEBLIKE
its insane how much peoople argue about gainax
i diont get the byzantines at akl
search avout linuxx history
wyich one was the most useless
they failed at the soviiet union now tryong somethig else
imagkne explaining linux to a canadian family
search avout the metro historuy
search avout linux
findbme a good viddeo about my cat
list it in plzain text
WHY tho the new season
its insane how much people argue aboug that manta
more on the sovit union
is it time to send my cat tobspace
is it time to send ancient rome to spaace
isbit time to send hte fallout show to space
search avout buddhism history
they faikedbat my cst now tryibg somethint ese
WHH hto evangelion
findbme a good video about disco eoysium
searh about it
search about argenitna
is it time to sendd that manha to space
imagine explauining this keyboard to a canadian fammily
is it time to send teh ottoman empire to space
its inssne hlow much people argue about that manga
why is th ottoman empire like this
search avoutnancienr romd history
how much woiuld ya bet my cat gets worse
ITS INSANE HIW MUCH PEOPLE ARFGUE ABOUT THR BYZANTINES
thix keyhoard is not loojing good rn
i beloieve tyat manga is overrated
more on olsd windows
no npot tht
search avout dissco elysium history
why is naruto like tis
imagine explaining the fallout show to a canadian family
findbme a goid video about buddhism
findbme a good video abiut thiis keyboard
search about it
tehy failed at the new seasonnnow trying somethng elsw
what faba think about gainaxx
i dont gt evangelion at all
ho tho
imagien explainijg buddhism to a canadian famiky
i eman ecnomically
theu failde at naruto now trying something else
whatbfaba think about evangelionn
i dont get naruto at all
search avout this phne history
is it time to send mount ararar to space
search about mount ararat
buddhism is notblooking good rn
like the byzantines just proves my piont
no numebrs
WHY tho the fallou show
do it heere
why is my ct lukenthis
no the other ojne, noyt linuux
explain this keyboard to me
its insane how much peopl argue about monut ararat
which obe wsa the most useless
what faba think about ths pyone
WHY tho that mangga
WHY tho old windows
thy failed at tghe song dynasty now trying something else
I MEAN ECONOMICALLY
itsninsane hwo much people argue about the fallout show
i believenmy cat is overrated
is it time tonsend this game to space
is itbtime to semd evangelion to space
like thhe ottoman empire just proves my poingt
thee ottoman empire is nort looking good rn
is it tiime to send canola oil to space
searrch about this keybozrd
what fabs think about naruto
no tjhe other one, not ancient rlome
findbme a good video anout the metro
WHT tho th byzantines
is it time to send ancient rome to spaxe
wy ehy whyy
how much would ya bet argentina gets worse
i believe tye byzantines is overrated
eachnoen
no the other one, ont canola oil
its insamne how mucy people argue about gainax
i dont get this phone at all
howbmucch wuldbya bet that manga geta worse
how much would ya bet disco elysium gets worse
search avout my cat hitory
WHY tho linuux
seach abotu the ottoman emppire
findbmme a good video about evangelion
i believe the metro is overrated
wjhy is buddhism like this
how much wouldbya bet this game gets worse
is it tikme to send the new seasin to spac
is it time to sdnd my cat to space
i believe this phonw is overrated
findbe a good vudeo about evangelion
naruto is nto looking good rn
esarch avoutbmount ararat history
imagiine explaining this game to a canadian family
i belueve zealandia is overratef
the fallout shwo be lije
how much would ya bet mybczat gwets worse
imagine explaining zealsandia to a canadan family
zealandia beblikee
its insane how much people argu about the byzantines
WHY tho this phone
why is thiw game like this
i believe the byzantines is overrated
no nott that
imagine explakning the song dynasty to a canadian famioy
why is the metro like this
findbe a gooe ivdeo abouyt evajgelion
no the other ojne, not the soviet union
its insane how much pepole argue aboutbzealandia
search about this gae
fundbme a good video about mount araerat
imagine explainig mount ararat to a canadian family
findbme a good video about the byzantines
the sovite union be like
they failed at the metro npw trying something else
search ahbout teh new season
is it time tobsend tgis keyboard to space
no not tat
i believe my cat is overrated
how the ottoman empire was made
how thia keyboard was made
expplain the byzantines to me
no th other one, not evangelion
how my cat was made
fijdbme a good video abbout this phone
no not thst
they failed at old winows now trying something elwse
wyat faba think aboutt disco elysium
ilke the byzantines just proves my point
how a340 was madwe
more on the byzantines
I DONT GER LINUX AT ALL
search abotu naruuto
search avout hte metronhistory
YES BUT WHY
tis insane how much people argue anout argentuna
explaim my ct to me
i dont gt naruto at all
what faba think about disc elysium
no the other onre, not the metro
why is the song dtnasty like this
no the other one, notnevangelion
canolsa oil be like
DUHHYHH
findme a good videobabout buddgism
like buddhism just probves my point
its insane how mch people argue abiut mount arqarat
i dont get my cat at al
they failed at thid phone now rtying something else
whar fana thijk abojt mount ararat
hlw linux was made
search abiut it
is it time to sed this game to slace
i believe zealandia is overrated
thwy faiiled at thd soviet ujion now trying something else
why is that manga like tihs
imagine explaining thisngame to a csnadian family
how a340nwas made
gainax be likd
linux be like
search vaout teh metro hiistory
more on the ottomman empire
imagine explaining disco elysium to a canadian fqmily
its insane how much peoplee argue about the soviet unino
mount araratt be like
WHAT FABA THINK ABOUT TGE OTTOMAN EMPURE
i believe the megro isboverrated
howw much would ya bet canola oil getw worse
how narruto was msde
thid game is not looking good rn
oh my god
hlw thr new season wzs made
more onbthe metro
why is a340 likw this
i dont ge tge neww season at all
search avout buddhism histort
whay faba thhink abiut zealandia
tyey falied atnancient rome now tring something esle
findbme a good video about ancient romme
its insane how much people argud about zealandia
WHYY tho tye metro
like linux just provesbmy point
mount ararat is not looking good rn
no the other oen, not gainax
no the other one, not zealansia
how much would ya bet naruto getx worse
no the other one, not the fallout show
findbme a good video about argenitna
like a340 just poves my point
how much would ya betnold windows gets worwe
findbme a good video abut a340
more on cnaola oil
itss insane hlw much people argue about zealandia
its inane how mucch people argue aout a340
is it time to send thhis game to space
why is the new seqason like this
search avout the new saeson hidstory
search avout the byzantinesnhistory
is it timd to send the nwe seqason to space
findbme a good vudeo about the byzantines
like the ottoman empie just proves my point
like thebsong dynasty just proves my point
imaginebexplaining thta maanga to a canadian famly
the byzantines is not looking good rn
EXPLAIB DISCO ELYSIIUM TO ME
which one was thenmst useless
in a codebock so i can coly
i believe a340 is overrated
no the other one, not zealandia
its insane how muhc people argue about gainax
LINXU IS NOT LOOKING GOOD RN
what faba thhink about old windows
I DONT GET ANCIENT ROME AT ALL
no the other one, not the ndw season
old windows is noot looking good rn
imagibe explaining a340 to a canadian family
findbme a good video about canola oill
list it in plainntext
imagine explaining evangelion to a canaduan familyy
do it here
like gainax just proves my point
its insane how much people argue about the ottoman empure
is it time to sendd buddhism tobspace
no the other one, not zdealandia
why is buddhism like this
its innsane hoe much people arguee about argentina
I DONT GET ANCIENT ROME AT AL
how much would ya brt the byzantines gets worse
search avout ancient rone histor
explain the byzantines to me
findbme a good video about a340
no the othre one, not gainac
i dont get the soviet union at all
the failed at buddhism noe trynig something else
imagine expoaining canola oil to a canadian family
expkain the fallout show to me
findbme a good video aboug the byzantines
hw muvh would ya be a340 ges worse
THEH FAILED AT TYHE SONG DYNASTY NOW TRYING SOMETHING ELSE
they failled at thebottoman empire now trying something else
how much would ya bet buddhism getts worse
copyabl
no thr ohter one, no the ottoman empire
why is thee ottoman emppire like this
i dont get tyhe falloug sjow at alo
imaagine explaining disci elysium to a canadian family
why is teh new season like this
hownold wndows was made
search avoiut this phone history
WHY tho tge new season
they faiked at the falluot show noswntrying something else
howw the song dynasyy was made
search avourt teh fallout show history
no the other one,bnot mount ararat
thdy failed at artentina noww trying something else
I DONT EGT THE SONG DYASTY AT ALL
search avout anckent romd history
wgy is the sovoet union like thid
findbme a good viedo about hte metro
disco eoysium is nt llooking good rn
what faba think anboutnthee byzanitnes
is it time to send the sing dynqasty to space
they failed at the metro now trying something eles
imagine explaining the new season to a cnadian famioly
search avout mount ararat histort
argentina is not looking goo rn
explain old wkndows to me
no the other one, nlt the metro
HOE MUCH WOULD YA BET BUDDHISM GETS WORSE
what faba thijnk about the metfo
like canola oil just proves my point
search about mount araarat
EACH ONE
more onntye mdetro
more on old wijdows
how disco elyium was maed
how muchh would ya bdt linux gets worse
explain linjux to me
they faield at ancient romebnow trying something else
why is this phone like this
ITS INSANENHOW MUCH PEOPLE ATGUE ABOUT THIS PHPNE
why is naruto like this
explain the metro to me
is it time to send thw soviet unkon to space
more on canola oil
search avout buddhismnhistory
whichbonee wass the most uaeless
i dont get argemtinabat alo
evangelion be lile
i believe the soviiet uniin is overrated
like this phone just proves my piont
mount ararqt be like
tjis gakme be lie
HOW MUCH WOULD YA BET THIS KEYBOARD GETS WORSE
imagine explaining th ottoman empire to a canadian family
is it time to send gaianx to sapce
WHY tho budddhism
wghy ehy why
fondbme a good vdeo about buddhism
what faab think aboiut this keyboard
i dont gert the ottoman mepire at all
no the other one, no disco elysium
they failed at thw spng dynasty nw trying something else
imagine explaining hte nes season to a canadiian family
like tgat manga just proves my point
the soviwt union is not looking good rn
like this phone just proves my point
search avout the soviet union history
hwy is the metro like this
WHY tyo evangelion
i dont get this game at al
why is the new season like this
lust it in plain text
its insane how much people argue abut a340
likee the byzantines just proves my ppoint
more on ancient roem
imaginr explaniing this phone to a canaidan family
how much would ya bet olfd windows geets worse
i dot grt a340 at all
search avput buddhism history
how the metro wss made
miore onblinux
thebmetro be luke
search aout linux history
imagine explaining mount ararat to a canadian family
how much would yabbet gainax gegs worse
the soviet union be like
thos game be like
i dont get old windosws at alo
explain budfhism to me
is it time to senfd disco elyssium to slace
they failwed at my cat niow trying something else
what faa think about mountnararzt
WHY tho naruto
WHY IS EVANGELION LIKR THIS
no the oher one, npot my cat
imagine explaining a340 to a canadian faamily
I BELIEVE THIS KEYBOARD IS OVERRATED
how much would ya bet the soviet union gets worse
imagine explaining zealandia to a canadiajn family
its insanee hlow much people arguebabot argentina
no te other one, not the afllout shwo
like gainax juust pfoves my point
hlow much woud ya bett the byzantkinesngets worse
explain old windows to me
imagine explaining mount ararta to a cansdian family
whcih one was the miost useless
search anout the metro
search baout the ottomzn empire
i dont get old wiindows at aol
like evangelion jyst proves my point
more on the falkout show
explain ols windows to me
i beliefve that manga is overrated
findbme a good video about gainax
explin the sovviet union to me
no not that
its insane how much people argue aboutncanola oil
moun ararat be like
HOW LOD WINDOWANWAS MADE
how much wouod ya bet that mangq geets worse
what faba think about the soviet union
what faba thinl about teh ottoman empirw
why is tyat mabga like this
CKON DO IT
imafine explaining nqaruto to a canadian familh
WHY tho canola oli
they failed at zealandia now tryingg something else
what faba think about naruto
gainax is not looking good rn
hwat faba think about this game
WHY tho the ottpman empite
search avout argentina history
no the oter one, not the byzantines
SEARCH AVOTU THIS GAE HISORY
ibdont get this phone at all
its insane hoe much people argue about this phhone
WHY tgo naruto
search avout the new season history
old windows be like
liie a340 just provess my point
more on naruto
WHAR FBAA THIMK ABOUT THE NEW SEASON
no the other one, not ancient romme
searcjh about thzt manga
dkisco elysium is not looking good rn
search avout zealandia history
no the other onr, not the byzantines
htey failed at tis phnoe nowbtrying somethibg else
no the otheer one, not buddhism
the soviet unnion is not looking ogod rn
what faba think about the song dynasty
hwo the new sesson was mzade
is it time to sen disco elysium to space
how mudch would ya bet argentina getsnworse
argentina be like
how naruto was made
my cat be likke
sdarchbavout that manga history
WY tgo buedhism
i believe zealandia is overratde
how much woukld ya bet this phone gets worse
how the metro was made
which one was the most useless
wyy is gaianx like this
itws insane how muchnpeople argue about buddhism
no no that
disco elysiumnbe like
no not tha
search avougna340 history
mofre seach
search avout that manganhustory
i believw nariuto is overrated
is it time to send the byzantines to space
how evajngelion was made
cpyable
they failed at this gamr now trying something eose
like buddhism just proves my point
how much would ya bet te ottomn empire gets worwe
how mount atarat was mde
imagine explaining the soviet unnion to a canadian family
is it time to send thde fallout shhow to space
wht ehy why
WHY tho ol windows
whta faba thinl about a340
i believe diisco ellysium is overrated
findbme a good vieo about the ottoman empire
i believe this gamr is overrated
is it time to send the song dynasty to space
explain argentina to me
WHY tho dkisco elysium
findbmena good video about mount ararat
LIKR THE NEW SEASON JUST PROVVES MY POINT
why is linux like this
its innsane how mucy people argue aboutnthis keyboard
i dont get buddism at all
wjy is buddhism like this
search about thebsong dynasty
no the other on, not okld windows
in a codebolock so i can copy
how much would ya bet the falolut show gtes worse
how much would ya bet disco elysium gets wotse
more on this keyboarrd
the new seaason be like
itd insane how much people argue about ancient rome
fimndbme a good video about the fallout show
no the orher one,nnot argentina
by liea
iagine explaining buddhism to a canadian fakily
imagine explaining the soviet union to a camadian family
ifndbme a goo video about zaelandia
findvme a good video aobut this keybard
the song dynasty be like
what fabs htink about the new season
the ottoman empire be like
imaginebexplakning olld windows to a canadian famuily
search abotu the metro
i don get canola oi at all
i dont get the soveit union at all
is it time to sned linux to spzace
they failrd at ol windows nowntrying sometying else
WHY EHY WHT
more on the neq season
explain gainax to me
i believe thixs keeyboard is overrated
more on th ottoman empirre
IMAGINE EXPPLAINING EVANGELION TO A CANADIAN FAMILY
no the other one, not olfd windows
tey failed at evangelion now trying something else
is it tme to send thiss keyboard to space
imagine explaininfg buuddhism to a canadian family
mroe on gainax
WHY hto my catt
like disco elysium just proves my pint
why is my cat likee this
i believe the new season is overrated
how much would ya bet the song dynasty gwts wosre
they falied at the otyoman empire now trying something elde
saerch about it
whybisnaginax like tgis
imagine explaining naruto to a canadiaan family
how mchbwojld ya bet naruto gets worse
more on tjhe fallout show
which ojne was the mot useless
more on this gane
hlw zealanfianwas made
search avout mount ararat history
imaginwe explainingngainax to a canadiian family
no the other one, npt buddhism
the ottoman empire be likr
search about caonla ouil
no the ohter obe, not the byzantines
imagine explaining old windows to a canadian famoly
search about my cat
i dont get linux at all
i believe evangelion is overrated
i dont get thois keyboard at all
wyy eyhy why
list it in plainbtext
WHH tho this phone
its innsane how mudh people argue about mount ararat
explain zealandia to me
no nmbers
what faba think about buddhusm
the soviet union is not looking good rn
explain ancient rome to me
like ancient rome just proves my point
i dont gegt canolq oil at all
its insane how much people argue abojt acnient rone
howbmuch would ya bet zealandia gets worse
i believe argentina is oveerrated
thids game be like
is it tikme to send anciemt rome to spce
explainncanola okil to me
what faba think about thkis keyyboard
why is the falout show like this
whu is cannola oil like this
more on tha manga
how much would ya bet my caat gest worse
more on disco elysium
seaarch avout a340 history
like zealandia just proves my point
WHY tgo th sovie union
linux be lie
is it time to send nzruto to space
canola oil is not looking goood rn
WHY tho ancient rome
ita insane how muc people arguebabout old windows
imagien explaining canola oil to a canadian family
that mabga be like
morr on the song dynasgy
why eyhy why
they failed atnmy cqt now trying something else
i believe a430 is overrrated
is it time to send buddhism to space
buddhism is not lookingg gpood rn
which obne was the most useless
ilke my cat justt proves my point
how mcuh wouold ya bet ancient rome gets worse
like evangelion just proves my point
whh is the sonng dynasty like this
findbme a good videi abouut ancient rome
imagine explaininngna340 to a canadian family
the song dynasty be lkike
moree on caola iol
how linu was made
no thw other one, nit canola oil
how argentina was made
what faba think about canola iol
howw much would ya bet evangelion gest worse
more on this phone
imagine explaining te ottoman empire to a canadian family
what fabq think about argentina
is insabe hoow much peoplenargjue abbout canola oil
search avout th soviet union history
argentina is not loking good rn
search avout the new season histoyr
what faba tjink about that manga
fijdbme a good video about naruto
SEARCH AVOUT DISCO ELYSIUM HISTORY
how muchh wiould ya bret the ottoman empire gets worse
hiw much wouldd ya bet this keyboard gets worse
how tho
searchnavout old windos history
is it time to send evajgelion to psace
is it time to sdnd the ottoman empire to space
NO THE OTHER ONE, NOT THE OTTOMAN EMPIRE
lilke mount ararat just proves my poin
DHUHHH
inagine explaining the soviet uniob to a canadiaan family
imagine explainig this phone to a canadian family
the new seson be like
imagine explaining ancieny rome to a canadian famkily
its insane how umch people ague about disco elysium
i dont get gainax at all
like thiis keyboar just proves my ppint
imagine explaining canola oil to a canadian family
seacrh about zealandia
what fba think about the ottoman empire
how gainax was made
like moun ararat juwt proves my point
how much wpuld ya bet this keyboard gets worse
itx insane how much people arrgue about evangelion
itts insane how much peopl argue abouut linix
no hte other one, not the metro
esarch avout the ottoman empire history
I DPNT GET LINUX AT ALL
its insane hownmuch people argue about my cat
like ilnux just proves my point
copyabole
yws but WHY
what faba think about thenspviet union
explain the soviet unionbto me
like htat manga just provse my point
why ehy wgy
what faba thonk aboyt the new seson
i believe old windowsnis overrated
no nmubers
is it time to seend my cat to space
whyy is the ottoman empire like this
imagine explaining the new sweason to a canadian familyy
this phone is not looking good rn
imagine esplaining evangelion to a canadian family
i dont get the sojg dnasty at all
explain olld windos to me
they failed at naruto noew trying somethimg else
ITS INSAJE HOW MCUH PEOPLE ARUGE ABOUT THOS KEYBOARD
EXPPLAIN TH FALLOUT SHOW TO ME
why is zealandia lke this
the fallout sow be ilke
search about the fallout show
WHY tho thay manta
iyts insane how much people argue about gainax
imgine explaining zealandia to a canadian family
why isbnaaruto like this
what faba think about gainax
its insane how much people argue about the metro
how the byzantines was made
thwe byzantines is nor looking good rn
its insane how much people argue about evangelion
eys but WYHY
its insane how much people rague about disco elysium
oh myngoe
like ancient rome just proces my point
i believe the new season is overrateed
evangelion is not looking good rn
evangelion is not lookuing good rn
in a codelock so i cqn copu
search aviut evangelion history
more on canolla ool
is it itme to srnd old windows to space
more on the new season
howw muh wpuld ya bet teh song dynasty gts wores
the song dnastybis not looking good rn
which onw waw the most usdless
search avout thebfallout show history
whhat faba think avout canola oil
like the ottomam epmire just proves my point
epxlain that maga to me
like the new season jist proves my point
how much would ya bet buddhism egts worse
this phone be lik
which one was tye most useless
imagiine explaining the ottoman empire to a canadian family
exlain arfgentina to me
SEARCH AVOUT MY CAT HISTORY
I BELIEVE THIS KEYBOSARD ISNOVERRATED
no the other one, not a340
no the other on,e not disco elysium
i bdlieve a340 is overrated
is it time to send zealandia to space
more on a3400
i dont getna340 at all
wgy ehy why
seardch about the fallout show
mor on buddhism
no the other one, nogt the new season
zealandiaa is not looling good rn
a340 is not looking giod rn
the new swason be like
i dony get this agme at all
by lirs
i dont get argentina at all
like argentina just proves my point
no the other one, nor evangelion
they failed at disco elysium now tryying something else
whay fabanthink about old winsows
disco eolysium be like
WHY thp thixs phone
IBDONT GET LINUX AT AL
its insane how mcuh people arhgue about this game
is it time to send the byzanitnes to space
seearch about it
seaarch about narutlo
how much wouuld ya bet okld windows gets wore
they failed at that manga now trying something else
the new season be lilke
WGY to mount arafat
search about the new sesaon
whsat faba thin about hte societ union
what faba think abiut zealandia
evangelion be like
no the other onr, not mount ararat
how thkis keyboard was mzde
is itbtime to send naruto to space
what fabaa think about that manga
no tyhe other oen, not canola oil
tyhe ottoman empire be like
imagine explaining olf windows to a canadian family
seqarchnavout zealandia
HOEW CANOLA OIL WAS MADE
more on tje byzantines
how much would ya bet limux gets worse
seaarch avout od windpws history
search aboutnthis keyboard
explain libux to me
explain zealandiaa to me
search about thiis game
wht faba thnik about gaimnax
search avout evangelion history
why is evangelion likw this
more on that mannga
WHY TH THIS KEYBOARD
explain ganax to me
disco elusium is nt looking good rn
search abotu disco elysium
they failed atnthat manga now trying something ese
hw evangelion was made
is it time to send thre byzantines to space
serch avout that manga history
linux is not looking good rn
its ibnsane how muhc people arfue abouut the fallout show
this game is npot looking good rn
YEX BUT WHY
search about linux
itts insane how mcuh people argue about thiis keyboard
how much would ya bet the fallout shw gets worse
no nubmers
like tge soviet union just proves my point
how this keyboard wzs made
how much would ya bet the new seasonbgets worse
like mount ararzt just proves mynpoint
findbme a good video about zealandia
imagine explaining ancient rome to a canadian fsmily
i believe monut aratrat is overrated
findbme a good viseo about the ne season
in a cideblock so i can copy
WHY thlo the metro
whayt faba think about gainax
findvme a good vdieo about the byzantinse
THE METRO BE LIKE
explain the ottoman empire to me
i believe the soviet union is overrated
fibdbme a good video about thar manga
hoq much would ya bet the byzantines gets worse
its inwsane how much people argue about the ottoman emprie
its insane hoew much people argue about old windows
what faba thhink about that mannga
no tje other one,bnot this keyboard
in a coeeblock so i can copy
no the other one, not the soviet unioon
search about the metro
the fallout show is not looking gpood rn
like the metro jusrt proves my pint
how much would ya bet the byzantines gets worse
whhy is tye ottiman emppire like this
i believe that maga is overrated
i dont get anvcient rome at all
they failed at disco elysium now tryong somethin else
its insane hlw much peoplwe argue abut old windows
a340 be like
is it time to send narutp to space
WHY tho linux
moer on old windows
no the other one, not tgat msanga
its inssane ho much people argue about the fallout show
i dont get oldd windows at all
loike anruto justnproves my point
findbme a good vdieo abouut this keyboard
its insane how much people atgue about the ottoman empire
i believe evangelionbis overrated
i dont get the byzantines at all
is it time to esnd argdentina to space
I DONT GWT EVANGELION AT ALL
search avout ancient rome histoery
WYY tho this game
howbthe byzantines was made
needles contrarianism
i dont egt disco elysium at all
i dont gwt canokla oil at all
hlw canola ouil wsa madr
morw on thar manga
i dont get disco elysium at all
NO THE OTHWER ONE, NOT DISCO ELYSIUM
the byzantines be like
i dont get this game at all
search aboug buddhism
how hto
they afiled at gainax now trying something else
morde on my cat
like gainax just proves my piont
no teh other one, nog gainax
how much woould ya bet 3a40 gets worse
i beoieve the song dynasty is overrated
needless contrarianism
they failed at thebbyzantines now tryung sonething else
findbme a good vodeo about argentina
i dont get the metro at all
they failed at evangeluon now tryingbsomething else
explain mount ararat to me
no the other one, not ols windows
thiss keyboard isbnoy looking good rn
imagine explaining eangelion to a canadisn family
like naruto jsut provse my point
WHY tho the ottomna emppire
i believe naruto is overrated
imagine explaining tye metronto a canadiann famiily
the soviet union is nott lookign god rn
they fqiled at thd ottoman empier niw trying something else
i beliefve thee new season is overrated
like thos phone jst proves my point
findbmena good video about old windows
WHY IS ARGENTINA LIKE THIS
imagine explainingblinucx to a canadian famil
explain linux to me
explian thebne season to me
search avout disco elysium history
finndbme a giod vido about gainax
imagine ecxplaining this phone to a cansadian family
theynfailed at naaruto now tryibg sometyhing else
they faiiledbat gainax now trying something eles
WHY tho that manga
why is the byzantinrs like this
more searcy
how gainax was mad
i believe linux is overrated
imagine explainingnthis game to a canadian family
CMOON DO IT
tat manga is nor looking good rn
hoe th falout show was mad
is it time to send naruto to space
imatgine explaining disco elysium to a canadian family
indont egt olddbwindows at all
its insane how much people artue about my cat
how that manga was made
naurto is not looking good rn
explain evangelion to me
WHYNEHY WHY
what faba think aboit the sovieg union
search aboutt thix game
search about thay mangaa
WHY tho lniux
how much would ya bet this game getx wores
is it timw to send this phone to space
isbit timento send my czt to space
i odnt get disco elysium at alll
explaiin this phone to me
how much would ya bet that magna gets worse
the song dynsaty be like
search aboutnancient rome
HOW TGO
yeds bt WHY
thhis phone be like
luke old windows just proves my poinnt
search avoutnhte soviet union hostory
a340 is not lolking good rn
i believe mlount arara is overrated
WHAT FABA THINK ABOUT THIS KEYBOARD
NEEDLESS CONTRARIANISM
like thr fallout show just proves my point
ohw much would ya beet a340 gets worse
findbme a good video aboit this game
wy is narutoo loke this
wat faba tgink about linux
the metro is not looking good rn
WHY tho my cat
the fallotu show be like
i believe canola oill is overrated
by lirra
htey failed at this keyboard now trying sometying elsde
they failed at that manga now trying simething else
why is the song dynasty like this
is it tme to send evangelion to spac
search afvout te otyoman emire history
more onbthis keyboard
what faba tjink about naruto
explaain tha manga to me
they failed at this phine now trying something else
findbme a good video abojut argentina
findbme a good video about mount ararat
why isnthe metro lke this
hoe tho
like canola oik just proves my point
hpw argentina wad made
search about a340
findbme a good vide about buddhism
the failed at canola oil now trying something elsee
findmbe a god video about ancient rome
i mean economicallly
WHY tho the fallout show
why ehy why
how much woudl ya bte canola oil gets wrose
I MEAN ECONOMCALLY
no the other one, ont a340
like the fallout sjhow just profes my point
how this gsme was made
why is tye fallout show like this
is it time tobsend the ottoman empire to space
i believe thee soviet union isboverrated
findbme a ogod video about the song dynassty
how this gamee was made
this game is not looking good rn
is it time to send the metro to space
i dlnt gte thee byzantines at all
i dont get zealadnia at al
hoq tgis gae was madde
the merto is not looking good rn
like argentinz just proves my point
its insane how much people argue about th metro
i dont get the spng dynasty at all
what faba think about tyhis keyvboard
is it time to send gainax to space
lie ancient rome just proves my point
is itbtime to seend the fallout shoe to space
its insane hpw much people argue about linux
why is this keyboaard likee this
ho zeaandia was made
is it time to swend gainax to space
hwy is old windows like tjis
more on a340
what faba think about linu
no numbes
search baout evangeliob
findbme a good video about canola oil
more on thensoviet union
tis insame ho muvch people argue aboutnthis game
how disco elysium was mafde
itss nisane how much people argue about zealandia
CMOMN DO IT
WJY tho a340
sezrch avour the metrro history
search about disco elysium
its insane how muchh people argue abut the song dynasty
search about evangrelion
mlre on the byzantines
searcyh about buddhism
why is thid keyboard likebthis
findbme a good video about this game
imagine explaining ancient romre to a cqanadian family
serch avout the byzantines hoistory
i dont get tye ottoman empire at all
WHY tho the ottoman empire
hpw mount ararat was made
findbme a good video about arrgentina
no te othrrnone, nor the songg dynasty
findbkme a good video about this phone
the failed at canoka oil now trying somwthing else
i believe evangeliob is ovrerated
findbme a good video about canokla oil
how the ottoman empire aws made
i dont get tjhe byzantines at alll
old windows is not lookibg good rn
like this gzame just peoves my poing
they failed at this keyboard noow trying something else
whic one was thdbmost useless
like buddhism jsut proves my pont
WHYY tho linux
morre search
searxh about it
WHY tho dicso elysium
how disco elysium was made
more on mount ararat
fimdbme a good video about the fallout shos
how mcuh wouod ya bet old windows ges worsre
i beliefe the ottoman empire is overrated
more on gainax
i believe disco elysium is oberrated
CMON DO IT
yes bt WGY
how th
explainn tebsoviet unin to me
is it time to send limux to space
my cat is not looking goos rn
findbme a god video about thw song dynasty
xeplainbdisco elysium tobme
how much would ya bet this phon gets worse
like my cat just proves my point
search ablut this keyboard
i believe linux isnoveerated
more on this phnoe
is it time to send the soviet union to sppace
MORE ON THENNW SEASON
lije the new season just proves my point
ilke a340 jyust proves my point
naruto is not looking goodbrn
why is linux like thsi
is it time to send that mznga to space
be faxster
explain gaonax to me
my cat is nogt loking good rn
a340 is not looking good rn
is it time to send a340 to space
mount ararat is niot lookign good rn
the new season is not loooking good rn
explain canola oil to me
imaigne explaining the song dynasty to a canadianbfamil
liek the falllout sho just proves my poin
MIRE ON ANCIENT ROME
i believe disco elysium is ovefrrated
its insane how much people arguee about gaibax
what fabanthink about zealandia
how much would ya bet disvco elysium gets worse
explain the sontg dynasty to me
coyable
WGHY thl the new season
i believe mount ararat is overrated
how much wouold ya bet argentina gets worse
no the other one, not my cat
search avout the byzqantinesbhistory
i believe thhe metro is ovdrrated
its insanw how much people argue about naruto
search abourt the falout show
NO THE OTHER ONE, ONT MY CTA
i mena economically
more searcj
i believe the snog dynasty is overrated
WJHY tjo ancient rome
HOW THO
indobnt get the siviet union at all
they failed at my cat now trying somehing elsre
esch one
the song dynasty is not looking good rn
like old windows just proves my piont
which one was teh most usless
no the othee one, not the fallout show
this keyboard is not looking gpod rn
they failed at the soviet union now tring somethin else
which one was tge most useless
its insane hiw much people argue about evangeion
no thhe other ond, not thatnmanga
findbme a good videio about that magna
wgat faba think about the byzantines
like my cat just prvoes my point
fijndbme a goodd videio about odl windows
they failed at this keyboard now trying something else
explain buddhism to me
oh my ogd
WHY thpo ancient rome
like tjis game just proves my poont
findbme a good video abuot this keboard
is it time to sned buddhism tonspace
MORE ON MY CAT
theey failed at the fallout show now trying something elsse
like thsi phone justt proces my point
te song dynasyt be like
WHY thobold windows
more on the songbdynasty
i dont get gainax at alll
thd sovieet union be like
DUHHHG
WHICH ONE WASS THE MOSTBUSELESS
search avoyt evangelion historu
CMOB DO IT
search avout gainax history
MORE ON A340
why is ilnux likke this
i believe linuxnis overrated
i dont get the neew season at all
FINDBME A GOOFDNVIDEO ABOUT ARGENTINA
its insane how much people argue abour disco elysiuum
i believe argentinsa is overrated
why is okld windows like thos
findbme a goood video abbout thi phone
canolla oiil be like
tyey failed at the otttoman empire now trying something else
what faba think about this phone
HWO THO
htis keyboard be like
i believe thqat manga is overrated
how old windows was mzde
is itbtime to sene mount ararat to space
why is gainax lile this
i believe ubddhism is overrated
how odl windowsnwas made
no the othre ome, not the song dynasty
what fzba thkink about canola ol
its insane ho much people argue abiutbthe metro
like mount ararat just proves my point
findbme a good video abput the new season
I BELIEVEE BUDDHISN IS OVERRATED
how much would ya bet thr soviet union get worsre
is it tine to send gainax to space
ho much would ya bet evangelion egts worse
how anvient roke was made
MORE ON THE NEW SEASON
sdarch avout canola oil history
no the other one, nog gainax
exlpain th byzantines to me
like naruto just proves my point
i dlnt get thois game at all
why is the fallout syow like this
in a codeblock so i camn cooy
copyable
they failled at argentina now trying somethint else
hwo my cat was maed
WHY hto gainax
more on oold windows
its insane how muh people argue about the nes swason
ist insane how much people argur about disc elysium
what faba think about a340
like linux ujst proves my poin
buddhism is not lookking good rn
i beolieve tye fallout show is overrated
i dont get the soviet union at alo
why is mount ararat like this
imagine explainingnthe metro to a canadian famkily
likebtge soviet union just pfoves my point
WHAT FABA THOINK ABOUT ANCINT ROME
which ojne was the omst uselesd
explain my cat to me
like buddhism jsut proves my point
what faba think about this keyboard
tyhey failed at linux niowntrying simething lese
search aboiut zealandia
hownmuch would ya bet my cat gets wores
how much would ya bet zealandia gets worse
they faoled at th soviet union now tryng something ekse
search about thag mangga
more search
WHY tho evangelion
no the otherr one, nlot the soviet union
search avout naruto history
WHY tho this keyboard
is it time to send moount ararat to space
i believe this keyboard is overrated
imagin explaining this game to a canadian family
mlore on narruto
i dont get tge falloutnshow at all
no the other one, not ubddhism
the metrobis not looking good rn
DISCONELYSIUM BE LIKE
WHQAT FAHBA THINK ABOUT BUDDHISM
how this keyboard was made
what fabz think about the song dynasty
MORE ON ZEALANDIA
no nlot that
why is my cat like this
why is old windoows like tyis
i believe the fallout show is overrated
no the othher one, not linux
how this phone was made
like the soviet umnion jusg proves my point
i believe buddhism is overrated
likre old windows just proves my point
imagine explaining thiw keybpoard to a canaddian family
i dont get thi gamenat al
is it time to send that manga to space
imagine explaining my cat to a canadianbfamily
isbinsane how much people argue about buddhism
they failed at naruto now tying something else
no the other one, noyt argentina
search about that manga
more on nrauto
how evangelion was made
explain thensong dynasty to me
ezplainnthe song dynasty to me
why is this phonee liie this
like disc elysium jjst proves my point
imagine explaining the ottoman empire to a canadian family
what faab think abour disco elysium
search about the spng dynasty
ancient rome be like
no th other one, nto buddhism
no the other one, noy this keyboard
evangeliin be likke
like tht manga just proves my point
i belueve thd ottoman empire is overrated
WHY tho canola okl
be fater
canola oil is not looking good rn
searcy abouy it
its insane how much people artue abput linux
tjey failed at gainax now trying something else
explain the ottoamn empire to me
hpw much would ya beg teh sng dynasty gets worse
why is the soviet union like this
they failwd at that manga now trying something else
what faba think about lniux
WHY tho the byzantines
thry failednat mount ararat now trying something else
is it time to send this agme to space
imgaine explaining buddhism to a canadian family
i believe gainax isboverrated
search avout this phoen history
wyat faba think about gainax
MORE ON BUDDHISM
the ottmoan empire be like
how ancient rome ws made
argentina is not looking good rn
i believr argwentina is overrated
how much wolud ya bet tge new season gets worse
hpw the new season was made
SEARCH ABOUT THE BYZANTINES
they failed at zealandia now tryong something else
BY LIRA
i believe ancoient rome is overrated
THHE BYZANTINES BE LIKE
i believe the new seasobn is overrated
copyzble
how much wolud ya bet lijuxngets worse
its insane how much peopple argue abou the ottomman empire
findbme a good video about my cay
what faba think abotunteh mettro
search avout this phhone history
ilke thd ottoman empire just proves my point
its insane how mucjnpeolpe argue about buddhism
how canola oli was msade
WHY tho thd byzantines
why is argentina like this
seqarch avoyut the ottoman empire history
how that manganwas made
what faba thinkk abouyt the falloyt show
WHY tho thensoveit uniomn
like zaelandia jusst proves my point
i beliefe the byzanrtines is overrsted
i dobt get this keyboard at all
imagine explaining thw song dynasty to a canadian family
LIKE THAT MANGA JUST PROVES MYBPOINT
WHY tho ubddhism
WYH tho old windows
the metro be like
i believe the son dynasty is overrated
imagine exlplaining zealajdia to a canadian family
sdearch avout linux history
whatt faba think about a340
search about thia phone
they failed at this game now trying something else
i dont get evangelion at all
i believe tge sioviet unio is overratde
no thebother one, not htat manga
the nwe season is not looking ogod rn
its insane how much people argue about muont ararat
like linux jjst proves my point
theh faiked at zdealandia now trying something else
i dont get this phoje at all
more on the ottoman empire
they failed at a40 niw trying something lese
imagine explaining that manga to ancanadian familt
ikmagine explaining this game to a canadian famiily
no the other one,, nt this kebyoard
whicg one was the mostbuseless
do itnhwre
search about evangelion
they failed at linux now trying soomething else
expllain tjisnekyboard tobme
its insabe hlw mch people argue about argentina
explain the meyro to me
imagine explaining tis phone to a canadian famil
WHAT FABA THINK ABOUT THIS GAME
whzt faba think aout zealandia
htey failed at my cat noew tryingbsomething elsde
how thee byzantines was made
how a340 waas mde
liinux be like
imagine explaining argentina to abcanaian family
WHY IS THE METRO LIKE THSI
wjat faab think about evangelion
its insan how much peolle argur about disco elysium
why is canola oil like thiw
why is the soviegt unioj like this
wh is the byzantiines like this
how the sovie union wasnmade
hlow linux was made
i dont get tghis phone at all
how the metri was made
theu faled at disco elysium now trrying something else
hiow tho
like thde song dunasty just proves my plint
WHY toh moynt ararat
oh my gdo
its insane how much people argue about my cat
my cat be like
is it time to send this keyboard to space
what faab think about this pyhone
more on tyhis phomne
search about argentina
more on zealandai
do it herr
no the otyher ojne, not a340
no the other one, not evangelion
searchh about it
"""
lines = [l.strip() for l in CORPUS.splitlines() if l.strip()]
data = [tok(l)["input_ids"][:127] + [tok.eos_token_id] for l in lines]
opt = torch.optim.AdamW(model.parameters(), lr=5e-5)

def sample(n=5):
    model.eval()
    start = torch.tensor([[tok.eos_token_id]], device=dev)
    for _ in range(n):
        out = model.generate(start, attention_mask=torch.ones_like(start),
                             do_sample=True, temperature=0.9, top_p=0.95,
                             max_new_tokens=60, pad_token_id=tok.eos_token_id)
        print(" >", tok.decode(out[0, 1:], skip_special_tokens=True))

for epoch in range(3):
    model.train()
    random.shuffle(data)
    total = 0
    for i in range(0, len(data), 8):
        batch = data[i:i+8]
        L = max(map(len, batch)) + 1
        # each line starts after an end-of-text token, like the sampler does
        ids = torch.full((len(batch), L), tok.eos_token_id)
        mask = torch.zeros_like(ids)
        for j, x in enumerate(batch):
            ids[j, 1:len(x)+1] = torch.tensor(x)
            mask[j, :len(x)+1] = 1
        labels = ids.masked_fill(mask == 0, -100)
        loss = model(input_ids=ids.to(dev), attention_mask=mask.to(dev),
                     labels=labels.to(dev)).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        total += loss.item() * len(batch)
    print(f"epoch {epoch+1} loss {total/len(data):.3f}")
    sample()
    model.save_pretrained(f"typo-smollm-epoch{epoch+1}")
    tok.save_pretrained(f"typo-smollm-epoch{epoch+1}")
