module BenchmarkDevice (benchmarkDevice, finishUpdate) where

import Control.Exception (evaluate)
import Control.Monad (void)
import GHC.TypeNats (KnownNat)
import Synapse.Tensor qualified as T
import Synapse.Tensor.Backend qualified as Backend
import System.Environment (lookupEnv)

benchmarkDevice :: IO (String, Backend.Backend)
benchmarkDevice = do
    device <- lookupEnv "SYNAPSE_BENCHMARK_DEVICE"
    case device of
        Nothing -> pure ("cpu", T.defaultCPU)
        Just "cpu" -> pure ("cpu", T.defaultCPU)
        Just "gpu" -> do
            target <- Backend.createGPUTarget 0
            pure ("gpu", Backend.GPU target)
        Just name -> fail $ "Unknown benchmark device: " ++ name


-- Read a small updated bias tensor before recording the step boundary.
finishUpdate :: KnownNat n => T.TensorData '[n] Double -> IO ()
finishUpdate = void . evaluate . sum . T.toList
