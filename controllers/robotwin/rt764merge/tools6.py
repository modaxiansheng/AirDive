"""strike6, face6 and hang6 end with tools6.session. In this package they write the same record as every other skill."""
import contact5
SKILLS=dict(strike='strike6',fan='face6',mug='hang6')
def session(env,obs,skill,run):return contact5.session(env,obs,obs.instruction,SKILLS[skill],run)
