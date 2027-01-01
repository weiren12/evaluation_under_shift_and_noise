import warnings

import numpy as np
import pandas as pd


def ba(cm, adjusted=False):
    # Balanced Accuracy formula
    cm = np.asarray(cm, dtype=float)

    balAccClass = np.array([cm[i, i] / cm[i].sum() for i in range(len(cm))])
    balAcc = np.mean(balAccClass)

    if adjusted == True:
        chance = 1 / len(cm)
        adj_balAcc = (balAcc - chance) / (1 - chance)
        adj_balAccClass = (balAccClass - chance) / (1 - chance)
        return adj_balAcc, adj_balAccClass

    return balAcc, balAccClass

def raba(ba1, ba2, k1, k2=None, min_ba=0.75, tol=1e-10):
    # Relative Adjusted Balanced Accuracy formula
    """
    The minimum value of Balanced Accuracy is followed the rules of Panić et. al., 2027.
    The model scored less than 70% in baseline training and testing are not suggested to apply this value.
    """
    ba1 = np.array(ba1)
    ba2 = np.array(ba2)
    chance1 = 1 / k1
    chance2 = 1 / k2 if k2 is not None else chance1
    baDs = (ba1 - chance1) / (1 - chance1)
    baDt = (ba2 - chance2) / (1 - chance2)

    if np.any(baDs <= tol):
        raise ValueError("Source BA must be above chance.")
    if np.any(ba1 < min_ba):
        warnings.warn("Source BA is below min_ba; results may be overconfident.")

    # Class scores can be below chance, so check overall BA only
    targetOverall = baDt.mean(axis=1) if baDt.ndim == 2 else baDt
    if np.any(targetOverall < -tol):
        warnings.warn("Target BA is below chance.")

    return baDt / baDs


def testBA(k1=4,n1=100, ibF=1,uniform = True):
    # Generate Confusion Matrix List
    # k      : Number of class
    # n      : Number of data
    # ibF    : Imbalance Value Ratio
    # uniform: Uniform increment or different increment 

    rInc = n1 + 1 if uniform else n1*ibF + 1
    ds1 = np.arange(0, rInc)
    balAcc, balAccClass, adjBalAcc, adjBalAccClass = [], [], [], []
    cms = []
    if ibF < 1:
        raise ValueError(f"Value must be at least 1, got {ibF}")
    if k1 < 3:
        raise ValueError(f"k1 must be at least 3, got {k1}")
    for i in ds1:  
        # Generate a matrix with every class has n1 data
        cm = np.zeros((k1, k1), dtype=int)
        cm[:, 0] = n1
        cm[-1, 0] = n1 * ibF
        cm[-2, 0] = n1 * (ibF - 1) if ibF > 1 else n1

        # Last 2 column + 2 each time with imbalance value 
        cor_1 = min(i, n1)
        for j in range(1, k1 - 2):
            cm[j, j] = cor_1
            cm[j, 0] = n1 - cor_1

        cor_2 = min(2 * i, n1)
        multiplier = ibF - 1 if ibF > 1 else 1
        cm[-2, -2] = cor_2 * multiplier
        cm[-2, 0] = (n1 - cor_2) * multiplier

        # Last column with imbalance value 
        cm[-1, -1] = i if not uniform else i*ibF
        cm[-1, 0] = (n1 * ibF) - i if not uniform else (n1 * ibF) - (i* ibF)

        assert (cm[:-2].sum(1) == n1).all()  # check all rows except the last two
        assert cm[-2].sum() == (n1 * (ibF - 1) if ibF > 1 else n1) # check all rows except the last two
        assert cm[-1].sum() == n1 * ibF  # last row only
        balAcc.append(ba(cm, adjusted=False)[0])
        balAccClass.append(ba(cm, adjusted=False)[1])
        adjBalAcc.append(ba(cm, adjusted=True)[0])
        adjBalAccClass.append(ba(cm, adjusted=True)[1])

        cms.append(cm.copy())
    return balAcc, adjBalAcc, balAccClass, adjBalAccClass,cms


## PI: Monotonicity Test
# Method 1: Check the increasing trend
# Do raba increase with balanced and imbalance dataset 
def check_PI(raba):
    raba = np.asarray(raba, dtype=float)
    checkDiff = np.diff(raba)
    if (checkDiff < -1e-10).any():
        print("PI Test - Monotonicity: Fail")
    else:
        print("PI Test - Monotonicity: Pass")


## PII:  Class Sensitivity Test
# When increase 1 data in different Class, How much weightage is given
# Compare balanced with imbalanced class data when increase by 1
# Should use the output from uniform equal false
def check_PII(raba):
    raba = np.asarray(raba, dtype=float)
    out1 = raba[1:-1, 1]
    out2 = raba[1:-1:, -1]
    checkDiff = np.isclose(out1, out2, rtol=1e-6, atol=1e-10)

    if checkDiff.all():
        print("PII Test - Class Sensitivity: Fail")
    else:
        print("PII Test - Class Sensitivity: Pass")


## PIII: Class Decomposability
# Check do RABA is the mean of output
def check_PIII(rabaAll, rabaClass):
    rabaAll = np.asarray(rabaAll, dtype=float)
    rabaClass = np.asarray(rabaClass, dtype=float)

    rabaClassOut = np.mean(rabaClass, axis=1)
    checkDiff = np.isclose(rabaAll, rabaClassOut, rtol=0, atol=1e-10)
    if not checkDiff.all():
        print("PIII Test - Class Decomposability: Fail")
    else:
        print("PIII Test - Class Decomposability: Pass")


## PIV: Prevalence Invariance
# Do recall change if class size change?
# Use uniform output
def check_PIV(raba):
    raba = np.asarray(raba, dtype=float)
    out1 = raba[:, 1]
    out2 = raba[:, -1]
    checkDiff = np.isclose(out1, out2, rtol=0, atol=1e-10)
    if not checkDiff.all():
        print("PIV Test - Prevalence Invariance: Fail")
    else:
        print("PIV Test - Prevalence Invariance: Pass")


## PV: Chance Correction
# Do RABA reach 0 after chance corrected?
# Check first row as first row is corrected chance

def check_PV(raba):
    raba = np.asarray(raba, dtype=float)

    checkDiff = np.isclose(raba[0], 0, rtol=1e-6, atol=0.0)

    if checkDiff.any() == False:
        print("PV Test - Chance Correction: Fail")
    else:
        print("PV Test - Chance Correction: Pass")


### Check the Class Number Sensitivity
## ks > kt
def check_classeffect1(k2):
    ba = 1
    k1new = k2 + np.array(range(10))
    output = raba(ba, ba, k1new, k2)

    print(f"Target Domain Class Number: {k2}")
    print(f"Source Domain Class Number: {k1new}")
    print(f"RABA Output: {output}")

    if np.isclose(ba, output, rtol=1e-6, atol=1e-10).all():
        print("Identity Test: Pass")
    else:
        print("Identity Test: Fail")


def check_classeffect2(baTest, k2):
    k1new = k2 + np.array(range(9))
    output1 = raba(baTest, baTest, k1new, k2)
    output2 = raba(baTest, baTest, k2, k1new)

    print("--------------------------------------------------------")
    print("Effect of Increasing Source Domain Classes Number")
    print("--------------------------------------------------------")
    print(f"Target Domain Class Number: {k2}")
    print(f"Source Domain Class Number: {k1new}")
    print("RABA Output:", np.array2string(np.asarray(output1), precision=2, floatmode="fixed"))

    print("--------------------------------------------------------")
    print("Effect of Increasing Target Domain Classes Number (OOD)")
    print("--------------------------------------------------------")
    print(f"Target Domain Class Number: {k1new}")
    print(f"Source Domain Class Number: {k2}")
    print("RABA Output:", np.array2string(np.asarray(output2), precision=2, floatmode="fixed"))
    outputTest1 = np.diff(output1)
    outputTest2 = np.diff(output2)

    if (np.diff(outputTest1)).any() or np.diff(outputTest2).any() > 0.05:
        print("Class Effect: Overconfidence")
    else:
        print("Class Effect: Reliable Change")
    return output1, output2


## RABA: Relative Adjusted Balanced Accuracy
# ba1 : BA(D(s)->s)
# ba1 : BA(D(s)->t)
# k1  : k(D(s))
# k2  : k(D(s)->t)
# k   : Number of Class
# n   : Number of data per class
# ibF : Imbalance Value Ratio
# uniform: Uniform increment or different increment

## %% Test 
# Total number of class
k0, n0, ibF0 = 4, 100, 1
ik0, in0, iibF0 = 4, 100, 9


bBA0, bABA0, bBACls0, bABACls0,bBACM0 = testBA(k1=k0, n1=n0, ibF=ibF0)
ibBA0, ibABA0, ibBACls0, ibABACls0, ibABACM0 = testBA(k1=ik0, n1=in0, ibF=iibF0)
ibBA1, ibABA1, ibBACls1, ibABACls1, ibABACM1 = testBA(k1=ik0, n1=in0, ibF=iibF0,uniform=False)

# Baseline: All using perfect condition of 100% or 1
baseline = [1] * (n0 + 1)  
baselineImB = [1] * (in0 + 1)
baselineClass = np.ones((n0 + 1, k0)) 
baselineClassImB = np.ones((in0 + 1, ik0))
baselineClassXuni = np.ones((in0 * iibF0 + 1, ik0))  

# raba1: Uniform Balance Dataset
raba1 = raba(baseline, bBA0, k1=k0)
# raba2: Uniform Imbalance Dataset
raba2 = raba(baseline, ibBA0, k1=ik0)
# raba3: Uniform Balance Dataset for Class Output
raba3 = raba(baselineClass, bBACls0, k1=k0)
# raba4: Uniform Imbalance Dataset for Class Output
raba4 = raba(baselineClassImB, ibBACls0, k1=ik0)
# raba5: Non-Uniform Imbalance Dataset for Class Output
raba5 = raba(baselineClassXuni, ibBACls1, k1=ik0)

## Check RABA Properties
# 5 Test
print("========================================================")
print("Appendix A.1: RABA 5 properties check ")
print("========================================================")

# PI
print("--------------------------------------------------------")
print("PI  : Monotonicity")
print("--------------------------------------------------------")
print("A correct prediction should increase metric's value.")
check_PI(raba1)
check_PI(raba2)

# PII
print("--------------------------------------------------------")
print("PII : Class Sensitivity")
print("--------------------------------------------------------")
print("A correct prediction in different data class number ")
print("should have different increment.")
check_PII(raba5)

# PIII
print("--------------------------------------------------------")
print("PIII: Class Decomposability")
print("--------------------------------------------------------")
print("The mean output from every class =  metric's value")
print("Eg: Micro Acc != mean output of every class acc")
check_PIII(raba1, raba3)
check_PIII(raba2, raba4)

# PIV
print("--------------------------------------------------------")
print("PIV : Prevalence Invariance")
print("--------------------------------------------------------")
print("The same ratio of correct/total per class should equal")
print("While the output of 1:1:1 should = 1:1:8")
print("Eg: (Total: 300) -> 50:50:50 vs (Total: 800)-> 50:50:400")
print("Eg: Micro Acc fail this test")
check_PIV(raba3)
check_PIV(raba4)


# PV
print("--------------------------------------------------------")
print("PV  : Chance Correction")
print("--------------------------------------------------------")
print("The min value of output = 1 / total number of class")
print("While the output of 1:1:1 should = 1:1:8 = 33.33%")
print("Eg: (Total: 300) -> 50:0:0 vs (Total: 800)-> 50:0:0")
print("Eg: Micro Acc fail this test")

check_PV(raba1)
check_PV(raba2)

## RABA Identity
# Check the properties of raba in perfect condition
print("\n========================================================")
print("Appendix A.2")
print("========================================================")
print("--------------------------------------------------------")
print("Appendix A.2: Identity Test for RABA")
print("--------------------------------------------------------")
print("When both BA = 1, RABA always 1 ")
check_classeffect1(10)

# Check the effect of target number class towards raba 
print("--------------------------------------------------------")
print("Appendix A.2: Class Effect for RABA")
print("--------------------------------------------------------")
print("When both BA != 1 & k2 < k1, larger k1 give smaller RABA.")
print("The chance correction of D(s)->s will decrease with k1.")
print("Higher k(D(s)) -> Lower Chance -> Higher BA(D(s)->s) -> Lower RABA")
print("Lower k(D(t)) -> Higher Chance -> Lower BA(D(s)->t)  -> Lower RABA")

a,b = check_classeffect2(0.51,2)

def check_classeffect3(k2):
    outputTest1,outputTest2 = [],[]
    baTest =[0.51,0.6,0.7,0.8,0.9]

    k1new = k2 + np.array(range(9))
    for i in baTest:
        output1 = raba(i, i, k1new, k2)
        output2 = raba(i, i, k2, k1new)
        outputTest1.append(output1)
        outputTest2.append(output2)

    outputTest1= np.vstack(outputTest1)
    outputTest2 = np.vstack(outputTest2)

    return outputTest1, outputTest2


a, b = check_classeffect3(10)
a = pd.DataFrame(a)
a.to_clipboard(index=False, header=False)
b = pd.DataFrame(b)
b.to_clipboard(index=False, header=False)