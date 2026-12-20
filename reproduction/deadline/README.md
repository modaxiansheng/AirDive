# Distinguishing timing from eventual outcome

    python3 -IBS deadline/check.py --tex AirDive_ICML2027.tex

This check uses only the complete development records in comparison/matched.csv and parallel/results.csv. The latter file's row field indexes the former, starting at zero. A, B and P are separate runs on the same 54 inputs. Matching inputs does not guarantee matching reset images. No row contributes to the full evaluation.

For each event, the median and inclusive P95 use its finite times in seconds. An event strictly before 5,000,000 microseconds counts as early. The Early column always divides by 54. The two final columns split early episodes by their eventual native verdict, including failures after timely motion. They sum to the numerator of Early. A completed trial without qualifying feedback still has a native verdict and stays in the denominator. A missing trial record would leave the panel incomplete.

One input had no qualifying feedback in A, followed by feedback before two seconds in B and P and failure in all three runs. B and P register early feedback on exactly the same 52 inputs. Among those inputs five failures became successes and two successes became failures. The two late episodes in each run succeeded. This is an association across matched development inputs. The result does not identify the effect of a particular code change or device.
