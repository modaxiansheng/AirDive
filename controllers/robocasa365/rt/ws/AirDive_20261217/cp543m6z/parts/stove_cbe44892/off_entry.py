"""Turn-off entry for every burner name knob.py knows (casa_v8/atomic). Until cp543m6f the front left and front right sentences went to version 1 and
the rear ones were refused. Every other file of the folder is the sealed part stove_cp5ctq, byte for byte."""
import knob
def accepts(text):
    t=knob.parse(text);return t is not None and t[0]=='off'
def run(text,first,send,grab,budget,judge=None):return knob.run(text,first,send,grab,budget,judge)
