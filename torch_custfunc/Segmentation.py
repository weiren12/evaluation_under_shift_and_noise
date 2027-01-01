import math
from dataclasses import dataclass

import numpy as np
import scipy
import scipy.signal
import scipy.stats
from numpy.lib.stride_tricks import sliding_window_view

from torch_custfunc.Scaler import Scaler


@dataclass
class Segmentation:
    windowSize: int = 2560               # Default: 2560
    trainingDataNumPerClass: int = 100   # Default: 100
    validationDataNumPerClass: int = 50  # Default: 50
    trainTestratio: float = 0.5          # Default: 0.5
    imbalanceRatio: float | None = None         # Default: 0.1
    testMode: bool = False               # Default: False
    normMode: str  = "raw"               # Default: "raw"/"segment"
    # ----------Optional----------
    noisedB: int | None = None           # Default: None
    oriFs : float | None = None 
    newFs : float | None = None
    fft : bool = False
    envelope: bool = False
    features: bool = False 
    seed: int = 0

    def __post_init__(self):
        # set condition for N and fault data
        if self.imbalanceRatio is not None:
            self.trainPortionIB= int(self.imbalanceRatio * self.trainingDataNumPerClass)
            self.testPortionIB = int((self.trainingDataNumPerClass / self.trainTestratio)-self.trainingDataNumPerClass)
            self.dataNumTotalIB = self.trainPortionIB + self.testPortionIB + self.validationDataNumPerClass
        self.dataNumTotal = int((self.trainingDataNumPerClass / self.trainTestratio) + self.validationDataNumPerClass)
        if self.normMode not in ("raw", "segment","pool"):
            raise ValueError(f"normMode must be 'raw', 'pool' or 'segment', got {self.normMode!r}")

    def getChannel (self,data):
        numChannels = min(data.shape) # Count number of channel
        axisTime = data.shape.index(max(data.shape)) 
        return axisTime, numChannels

    def resampling(self,data,kaiserBeta=12.98,rolloff=0.917,filterWidth=50):
        if int(self.oriFs) != self.oriFs or int(self.newFs) != self.newFs:
            raise ValueError(f"Sampling rates must be whole numbers, got {self.oriFs} and {self.newFs}")

        g = math.gcd(int(self.oriFs), int(self.newFs))
        up, down = int(self.newFs) // g, int(self.oriFs) // g
        maxRate = max(up, down)
        halfLen = math.ceil(filterWidth * maxRate / rolloff)
        h = scipy.signal.firwin(2 * halfLen + 1, rolloff / maxRate, window=("kaiser", kaiserBeta))
        axisTime = 0 if data.ndim == 1 else self.getChannel(data)[0]
        data = scipy.signal.resample_poly(data, up, down, axis=axisTime, window=h)
        return data

    def runSegmentation(self, data,scaler:Scaler | None = None, token: dict|None=None):

        if sum([self.fft, self.envelope, self.features]) > 1:
            raise ValueError("Choose only one of fft, envelope, features")
        if self.newFs is not None and self.oriFs is None:
            raise ValueError("oriFs is required when newFs is given")
        if (self.fft or self.envelope or self.features) and self.oriFs is None:
            raise ValueError("oriFs is required for fft, envelope and features")

        if self.newFs is not None and self.newFs != self.oriFs:
            data = self.resampling(data)
        fs = self.newFs if self.newFs is not None else self.oriFs  # sampling rate of `data` from here on

        
        if self.noisedB is not None:
            data = self.addNoise(data)

        segmentedData = self.segmentData(data, None if self.features else scaler, token)

        def transform(segments):  # (nSeg, W) or (nSeg, C, W)
            if self.fft:
                return self.fftplotxdc(segments, fs)[1]
            if self.envelope:
                return self.fftplotxdc(segments, fs, envelope=True)[1]
            if self.features:
                return self.featureTransform(segments, fs)
            return segments

        if isinstance(segmentedData, dict):
            return {k: transform(v) for k, v in segmentedData.items()}
        return transform(segmentedData)


    def addNoise(self, data):
        if data.ndim == 1:
            return self.addGaussianNoiseSingleChannel(data, self.noisedB,self.seed)  # single channel

        axisTime, numChannels = self.getChannel(data)
        chAxis = 1 - axisTime
        dB_values = [self.noisedB] * numChannels  # same dB, but applied per-channel

        noisy = data.astype(float).copy()
        for ch in range(numChannels):
            idx = [slice(None)] * data.ndim
            idx[chAxis] = ch
            idx = tuple(idx)
            noisy[idx] = self.addGaussianNoiseSingleChannel(data[idx], dB_values[ch])
        return noisy


    @staticmethod
    def addGaussianNoiseSingleChannel(data, dB, seed):
        rng = np.random.default_rng(seed=seed)

        signal_power = np.mean((data - np.mean(data)) ** 2)
        noise_power = signal_power / (10 ** (dB / 10))
        noise_std = np.sqrt(noise_power)
        noise = rng.normal(loc=0.0, scale=noise_std, size=max(data.shape))
        return data + noise

    def overlapRate(self,data,):
        totalLengthNeed = self.windowSize * self.dataNumTotal
        totalLengthActual = max(data.shape)

        if totalLengthActual > totalLengthNeed or self.testMode:
            overlapLength =  None   
        else:
            overlapLength = math.floor((totalLengthActual - 3 * self.windowSize) / (self.dataNumTotal - 3))
        if totalLengthActual < 3 * self.windowSize:
            raise ValueError(f"Signal has {totalLengthActual} samples; too short for windowSize {self.windowSize}")

        return overlapLength

    def segmentData(self, data, scaler:Scaler|None =None, token: dict | None = None):
        axisTime, _ = self.getChannel(data)
        if axisTime == 1:
            data = np.transpose(data)
        overlapLength = self.overlapRate(data)

        # if overlapLength is not None:
        #     print(f"Overlap Length: {overlapLength} data points")

        data = scaler.transform(data,axis=0) if (self.testMode or self.normMode=="raw") and scaler else data
        step = self.windowSize if overlapLength is None else overlapLength

        if self.testMode:   
            outputData = sliding_window_view(data, window_shape=self.windowSize, axis=0)[::step]
            return outputData

        else:
            if self.imbalanceRatio is not None and token.get("condition1", "") != "N":
                nTr, nVa, nTe = self.trainPortionIB, self.validationDataNumPerClass, self.testPortionIB

            else:
                nTr, nVa = self.trainingDataNumPerClass, self.validationDataNumPerClass
                nTe = self.dataNumTotal - nTr - nVa

            lenTr = (nTr - 1) * step + self.windowSize
            lenVa = (nVa - 1) * step + self.windowSize
            lenTe = (nTe - 1) * step + self.windowSize
            dataTr = data[:lenTr]
            dataVa = data[lenTr : lenTr + lenVa]
            dataTe = data[lenTr + lenVa : lenTr + lenVa + lenTe]


            if scaler is not None:
                if self.normMode=="raw":
                    dataTr=sliding_window_view(dataTr, window_shape=self.windowSize, axis=0)[::step]
                    dataVa=sliding_window_view(dataVa, window_shape=self.windowSize, axis=0)[::step]
                    dataTe=sliding_window_view(dataTe, window_shape=self.windowSize, axis=0)[::step]

                elif self.normMode=="pool":
                    axis = 0
                    dataTr = scaler.transform(dataTr,axis=axis)
                    dataVa = scaler.transform(dataVa, axis=axis)
                    dataTe = scaler.transform(dataTe, axis=axis)
                    dataTr=sliding_window_view(dataTr, window_shape=self.windowSize, axis=0)[::step]
                    dataVa=sliding_window_view(dataVa, window_shape=self.windowSize, axis=0)[::step]
                    dataTe=sliding_window_view(dataTe, window_shape=self.windowSize, axis=0)[::step]

                elif self.normMode=="segment":
                    axis = -1
                    dataTr=sliding_window_view(dataTr, window_shape=self.windowSize, axis=0)[::step]
                    dataVa=sliding_window_view(dataVa, window_shape=self.windowSize, axis=0)[::step]
                    dataTe=sliding_window_view(dataTe, window_shape=self.windowSize, axis=0)[::step]
                    dataTr = scaler.transform(dataTr,axis=axis)
                    dataVa = scaler.transform(dataVa, axis=axis)
                    dataTe = scaler.transform(dataTe, axis=axis)

            else: 
                dataTr=sliding_window_view(dataTr, window_shape=self.windowSize, axis=0)[::step]
                dataVa=sliding_window_view(dataVa, window_shape=self.windowSize, axis=0)[::step]
                dataTe=sliding_window_view(dataTe, window_shape=self.windowSize, axis=0)[::step]

            return {
            "TrainingData": dataTr,
            "ValidationData": dataVa,
            "TestingData": dataTe,
            }

    # ---------- Features Transform for Machine Learning Data ----------#
    def featureTransform(self,data, fs):
        data = np.asarray(data, dtype=float)
        timeFeatures = self.statsfeastime(data)
        fftFreq, fftAmp = self.fftplotxdc(data, fs=fs)
        envFreq, envAmp = self.fftplotxdc(data, fs=fs, envelope=True)
        fftFeatures = self.statsfeasfreq(fftFreq, fftAmp)
        envFeatures = self.statsfeasfreq(envFreq, envAmp)
        return np.hstack([timeFeatures, fftFeatures, envFeatures])


    def statsfeastime(self, data):
        dataMean = np.mean(data, axis=-1)
        dataStd = np.std(data, axis=-1,ddof=1)
        dataSkew = scipy.stats.skew(data, axis=-1)
        dataKurt = scipy.stats.kurtosis(data, axis=-1, fisher=False)
        dataRMS = np.sqrt(np.mean(data**2, axis=-1))
        dataPeak = np.amax(np.abs(data), axis=-1)
        dataAbsMean = np.mean(abs(data), axis=-1)
        dataRootAmp = (np.mean(np.sqrt(np.abs(data)), axis=-1)) ** 2
        dataShapeF = dataRMS/dataAbsMean
        dataCrestF = dataPeak/dataRMS
        dataImpulseF = dataPeak / dataAbsMean 
        dataMarginF = dataPeak/dataRootAmp

        return np.column_stack(
            [
                dataMean,
                dataStd,
                dataSkew,
                dataKurt,
                dataRMS,
                dataPeak,
                dataAbsMean,
                dataRootAmp,
                dataShapeF,
                dataCrestF,
                dataImpulseF,
                dataMarginF,
            ]
        )

    def fftplotxdc(self, data, fs, envelope=False):
        L = data.shape[-1]

        if envelope:
            data = scipy.signal.envelope(data,bp_in=(1,None),residual=None,axis=-1)

        data = scipy.signal.detrend(data, type="constant", axis=-1)
        L = data.shape[-1]  # length of signal
        amp = np.abs(np.fft.rfft(data,axis=-1)) / L  # length L//2 + 1
        amp[...,1:] *= 2
        freq = np.fft.rfftfreq(L, d=1 / fs)
        n = int(L/2.56)

        return freq[1:n+1], amp[...,1:n+1]


    def statsfeasfreq(self, freq, amp):
        m0 = np.sum(amp, axis=-1)
        m1 = np.sum(freq * amp, axis=-1)
        m2 = np.sum(freq**2 * amp, axis=-1)
        m4 = np.sum(freq**4 * amp, axis=-1)
        ampMean = np.mean(amp, axis=-1)
        ampVar = np.var(amp, axis=-1,ddof=1)
        ampSkew = scipy.stats.skew(amp, axis=-1)
        ampKurt = scipy.stats.kurtosis(amp, axis=-1, fisher=False)
        spectCen = m1/m0
        dev = freq - spectCen[..., None]
        spectSpread = np.sqrt(np.sum((dev) ** 2 * amp, axis=-1) / m0)
        rmsFreq = np.sqrt(m2/m0)
        expPeakRate = np.sqrt(m4/m2)
        irreF = m2/np.sqrt(m0*m4)
        covSpec = spectSpread/spectCen
        spectSkew = np.sum((dev) ** 3 * amp, axis=-1) / (spectSpread**3 * m0)
        spectKurt = np.sum((dev) ** 4 * amp, axis=-1) / (spectSpread**4 * m0)

        return np.column_stack(
            [
                ampMean,
                ampVar,
                ampSkew,
                ampKurt,
                spectCen,
                spectSpread,
                rmsFreq,
                expPeakRate,
                irreF,
                covSpec,
                spectSkew,
                spectKurt,
            ]
        )

