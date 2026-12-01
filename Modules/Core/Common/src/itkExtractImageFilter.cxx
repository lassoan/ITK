/*=========================================================================
 *
 *  Copyright NumFOCUS
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *         https://www.apache.org/licenses/LICENSE-2.0.txt
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 *
 *=========================================================================*/
#include "itkExtractImageFilter.h"
#include "vnl/algo/vnl_determinant.h"

namespace itk
{
/** Define how to print enumeration */
std::ostream &
operator<<(std::ostream & out, const ExtractImageFilterEnums::DirectionCollapseStrategy value)
{
  return out << [value] {
    switch (value)
    {
      case ExtractImageFilterEnums::DirectionCollapseStrategy::DIRECTIONCOLLAPSETOUNKOWN:
        return "ExtractImageFilterEnums::DirectionCollapseStrategy::DIRECTIONCOLLAPSETOUNKOWN";
      case ExtractImageFilterEnums::DirectionCollapseStrategy::DIRECTIONCOLLAPSETOIDENTITY:
        return "ExtractImageFilterEnums::DirectionCollapseStrategy::DIRECTIONCOLLAPSETOIDENTITY";
      case ExtractImageFilterEnums::DirectionCollapseStrategy::DIRECTIONCOLLAPSETOSUBMATRIX:
        return "ExtractImageFilterEnums::DirectionCollapseStrategy::DIRECTIONCOLLAPSETOSUBMATRIX";
      case ExtractImageFilterEnums::DirectionCollapseStrategy::DIRECTIONCOLLAPSETOGUESS:
        return "ExtractImageFilterEnums::DirectionCollapseStrategy::DIRECTIONCOLLAPSETOGUESS";
      default:
        return "INVALID VALUE FOR ExtractImageFilterEnums::DirectionCollapseStrategy";
    }
  }();
}

void
ComputeExtractedImageGeometry(const std::vector<double> &                        inputSpacing,
                              const std::vector<double> &                        inputOrigin,
                              const vnl_matrix<double> &                         inputDirection,
                              const std::vector<bool> &                          keptAxes,
                              unsigned int                                       outputDimension,
                              ExtractImageFilterEnums::DirectionCollapseStrategy strategy,
                              std::vector<double> &                              outputSpacing,
                              std::vector<double> &                              outputOrigin,
                              vnl_matrix<double> &                               outputDirection)
{
  const auto inputDimension = static_cast<unsigned int>(inputSpacing.size());
  if (inputOrigin.size() != inputDimension || inputDirection.rows() != inputDimension ||
      inputDirection.cols() != inputDimension)
  {
    itkGenericExceptionMacro("Input spacing, origin, and direction dimensions do not match.");
  }

  outputSpacing.assign(outputDimension, 1.0);
  outputOrigin.assign(outputDimension, 0.0);
  outputDirection.set_size(outputDimension, outputDimension);
  outputDirection.fill(0.0);

  if (outputDimension > inputDimension)
  {
    // copy the input to the output and fill the rest of the
    // output with identity.
    for (unsigned int i = 0; i < inputDimension; ++i)
    {
      outputSpacing[i] = inputSpacing[i];
      outputOrigin[i] = inputOrigin[i];
      for (unsigned int dim = 0; dim < inputDimension; ++dim)
      {
        outputDirection[i][dim] = inputDirection[i][dim];
      }
    }
    for (unsigned int i = inputDimension; i < outputDimension; ++i)
    {
      outputDirection[i][i] = 1.0;
    }
  }
  else
  {
    if (keptAxes.size() != inputDimension)
    {
      itkGenericExceptionMacro("Number of kept axes flags ("
                               << keptAxes.size() << ") does not match the input dimension (" << inputDimension
                               << ").");
    }
    // copy the non-collapsed part of the input spacing and origin to the output
    outputDirection.set_identity();
    unsigned int nonZeroCount = 0;
    for (unsigned int i = 0; i < inputDimension && nonZeroCount < outputDimension; ++i)
    {
      if (keptAxes[i])
      {
        outputSpacing[nonZeroCount] = inputSpacing[i];
        outputOrigin[nonZeroCount] = inputOrigin[i];
        unsigned int nonZeroCount2 = 0;
        for (unsigned int dim = 0; dim < inputDimension && nonZeroCount2 < outputDimension; ++dim)
        {
          if (keptAxes[dim])
          {
            outputDirection[nonZeroCount][nonZeroCount2] = inputDirection[i][dim];
            ++nonZeroCount2;
          }
        }
        ++nonZeroCount;
      }
    }
  }

  // if the filter changes from a higher to a lower dimension, or
  // if, after rebuilding the direction cosines, there's a zero
  // length cosine vector, reset the directions to identity
  // or throw an exception, depending on the collapse strategy.
  if (inputDimension != outputDimension)
  {
    switch (strategy)
    {
      case ExtractImageFilterEnums::DirectionCollapseStrategy::DIRECTIONCOLLAPSETOIDENTITY:
        outputDirection.set_identity();
        break;
      case ExtractImageFilterEnums::DirectionCollapseStrategy::DIRECTIONCOLLAPSETOSUBMATRIX:
        if (vnl_determinant(outputDirection) == 0.0)
        {
          itkGenericExceptionMacro("Invalid submatrix extracted for collapsed direction.");
        }
        break;
      case ExtractImageFilterEnums::DirectionCollapseStrategy::DIRECTIONCOLLAPSETOGUESS:
        if (vnl_determinant(outputDirection) == 0.0)
        {
          outputDirection.set_identity();
        }
        break;
      case ExtractImageFilterEnums::DirectionCollapseStrategy::DIRECTIONCOLLAPSETOUNKOWN:
      default:
        itkGenericExceptionMacro(
          "It is required that the strategy for collapsing the direction matrix be explicitly specified. "
          "Set with either myfilter->SetDirectionCollapseToIdentity() or "
          "myfilter->SetDirectionCollapseToSubmatrix()");
    }
  }
}
} // end namespace itk
