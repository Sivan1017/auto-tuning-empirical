#include <algorithm>
#include <assert.h>
#include <iostream>
#include <limits>
#include <math.h>
#include <sstream>
#include <stdio.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <time.h>

class TSP
{
	public:
		TSP(const double crossoverProbability, const double mutationProbability);

		static const unsigned int chromosones = 30, cities = 20, xMin = 0, xMax = 1000, yMin = 0, yMax = 500;

		void randomPopulation();

		void nextPopulation();

		double getBestFitness() const;

		std::string getBestPathString() const;

		double getLowestTotalDistance() const;

		double getAverageDistance() const;
	private:
		const double crossoverProbability, mutationProbability;

		double totalDistance(int const * const chromosone) const;

		double citiesX[cities], citiesY[cities];

		int *bestChromosone;

		int (* solutions)[cities],
			(* newPopulation)[cities];

		static double randomInclusive(const double max);

		static double randomExclusive(const double max);

		static bool areChromosonesEqual(int const * const chromosoneA, int const * const chromosoneB);

		double evaluateFitness(const int * const chromosone) const;

		int * rouletteSelection(double const * const fitness) const;

		void repairOffspring(int * const offspringToRepair, int missingIndex, const int * const other);

		void mutate(int * const chromosone);

		void crossover(const int * const parentA, const int * const parentB, int * const offspringA, int * const offspringB);

		bool hasDuplicate(const int * const chromosone, size_t populationCount);

		void copyToNewPopulation(const int * const chromosone, size_t index);

		static void setRandomPath(int * const chromosone);
};

using namespace std;

TSP::TSP(double crossoverProbability, double mutationProbability) : crossoverProbability(crossoverProbability),
	mutationProbability(mutationProbability), solutions(new int[chromosones][cities]), newPopulation(new int[chromosones][cities])
{
  srand(17);
	for(size_t coordinateIndex = 0; coordinateIndex < cities; ++coordinateIndex)
	{
		citiesX[coordinateIndex] = randomInclusive(xMax);
		citiesY[coordinateIndex] = randomInclusive(yMax);
	}

	randomPopulation();
}

void TSP::randomPopulation()
{
	for(size_t chromosoneIndex = 0; chromosoneIndex < chromosones; ++chromosoneIndex)
	{
		setRandomPath(solutions[chromosoneIndex]);
	}
}

double TSP::getBestFitness() const
{
	return evaluateFitness(bestChromosone);
}

double TSP::getAverageDistance() const
{
	double distance = 0;
	for(size_t chromosoneIndex = 0; chromosoneIndex < chromosones; ++chromosoneIndex)
	{
		distance += totalDistance(solutions[chromosoneIndex]);
	}
	return distance/chromosones;
}

string TSP::getBestPathString() const
{
	stringstream path;
	for(size_t gene = 0; gene < cities; ++gene)
	{
		if(gene != 0)
		{
			path << ",";
		}
		path << bestChromosone[gene];
	}
	return path.str();
}

double TSP::getLowestTotalDistance() const
{
	return totalDistance(bestChromosone);
}

void TSP::nextPopulation()
{
	double fitness[chromosones];
	for(size_t chromosoneIndex = 0; chromosoneIndex < chromosones; ++chromosoneIndex)
	{
		fitness[chromosoneIndex] = evaluateFitness(solutions[chromosoneIndex]);
	}
	
	int eliteIndex1 = 0, eliteIndex2 = 0;
	eliteIndex1 = max_element(fitness, fitness + chromosones) - fitness;
	this->bestChromosone = solutions[eliteIndex1];

	double highestFitness = 0;
	for(size_t chromosoneIndex = 0; chromosoneIndex < chromosones; ++chromosoneIndex)
	{
		if(chromosoneIndex != eliteIndex1 && fitness[chromosoneIndex] > highestFitness)
		{
			highestFitness = fitness[chromosoneIndex];
			eliteIndex2 = chromosoneIndex;
		}
	}

	size_t offspringCount = 0;
	copyToNewPopulation(solutions[eliteIndex1], offspringCount);
	++offspringCount;
	copyToNewPopulation(solutions[eliteIndex2], offspringCount);
	++offspringCount;

	while(true)
	{
		int * parentA;
		int * parentB;
		parentA = rouletteSelection(fitness);
		parentB = rouletteSelection(fitness);
		while (parentB == parentA)
		{
			parentB = rouletteSelection(fitness);
		}
		int offspringA[cities];
		int offspringB[cities];
		crossover(parentA, parentB, offspringA, offspringB);
		mutate(offspringA);
		mutate(offspringB);
		
		if(!hasDuplicate(offspringA, offspringCount))
		{
			copyToNewPopulation(offspringA, offspringCount);
			++offspringCount;
		}
		if(offspringCount == chromosones)
		{
			break;
		}
		if(!hasDuplicate(offspringB, offspringCount))
		{
			copyToNewPopulation(offspringB, offspringCount);
			++offspringCount;
		}
		if(offspringCount == chromosones)
		{
			break;
		}
	}

	for(size_t chromosoneIndex = 0; chromosoneIndex < chromosones; ++chromosoneIndex)
	{
		memcpy(solutions[chromosoneIndex], newPopulation[chromosoneIndex], sizeof(int) * cities);
	}
}

bool TSP::hasDuplicate(const int * const chromosone, size_t populationCount)
{
	for(size_t chromosoneIndex = 0; chromosoneIndex < populationCount; ++chromosoneIndex)
	{
		int genesCompared = 0;
		for(size_t gene = 0; gene < cities; ++gene)
		{
			if(chromosone[gene] != newPopulation[chromosoneIndex][gene])
			{
				break;
			}
			++genesCompared;
		}

		if(genesCompared == cities)
		{
			return true;
		}
	}

	return false;
}

void TSP::mutate(int * const chromosone)
{
	{
		double random = randomInclusive(1);
		if(random > mutationProbability)
		{
			return;
		}
	}

	int tmp;
	int random1 = (int)randomExclusive(cities);
	int random2 = (int)randomExclusive(cities);
	while(random1 == random2)
	{
		random2 = (int)randomExclusive(cities);
	}

	tmp = chromosone[random1];
	chromosone[random1] = chromosone[random2];
	chromosone[random2] = tmp;

}

void TSP::crossover(int const * const parentA, const int * const parentB, int * offspringA, int * offspringB)
{
	{
		double random = randomInclusive(1);
		if(random > crossoverProbability)
		{
			memcpy(offspringA, parentA, sizeof(int) * cities);
			memcpy(offspringB, parentB, sizeof(int) * cities);
			return;
		}
	}

	int cuttOffIndex1 = (int)randomInclusive(cities);
	int cuttOffIndex2 = (int)randomInclusive(cities);
	while(cuttOffIndex2 == cuttOffIndex1)
	{
		cuttOffIndex2 = (int)randomExclusive(cities);
	}

	unsigned int start;
	unsigned int end;
	if(cuttOffIndex1 < cuttOffIndex2)
	{
		start = cuttOffIndex1;
		end = cuttOffIndex2;
	}
	else
	{
		start = cuttOffIndex2;
		end = cuttOffIndex1;
	}
	memcpy(offspringA, parentA, sizeof(int) * cities);
	memcpy(offspringB, parentB, sizeof(int) * cities);

	memcpy(offspringA + start, parentB + start, sizeof(int) * (end - start));
	memcpy(offspringB + start, parentA + start, sizeof(int) * (end - start));

	for(size_t cityIndex = 0; cityIndex  < cities; ++cityIndex)
	{
		if((cityIndex  >= start && cityIndex  < end)) {
		}
		else
		{
			for(size_t substringIndex = start; substringIndex < end; ++substringIndex)
			{
				if(offspringA[cityIndex] == offspringA[substringIndex])
				{
					offspringA[cityIndex] = -1;
				}
				if(offspringB[cityIndex] == offspringB[substringIndex])
				{
					offspringB[cityIndex] = -1;
				}
			}
		}

	}

	for(size_t offspringIndex = 0; offspringIndex < cities; ++offspringIndex)
	{
		if(offspringA[offspringIndex] == -1)
		{
			repairOffspring(offspringA, offspringIndex, offspringB);
		}
		if(offspringB[offspringIndex] == -1)
		{
			repairOffspring(offspringB, offspringIndex, offspringA);
		}
	}
}

void TSP::repairOffspring(int * const offspringToRepair, int missingIndex, const int * const other)
{
	for(size_t patchIndex = 0; patchIndex < cities; ++patchIndex)
	{
		int *missing = find(offspringToRepair, offspringToRepair + cities, other[patchIndex]);

		if(missing == (offspringToRepair + cities))
		{
			offspringToRepair[missingIndex] = other[patchIndex];
			break;
		}
	}
}

void TSP::copyToNewPopulation(int const * const chromosone, size_t index)
{
	assert(index < chromosones && "Index out of bounds");
	for(size_t i = 0; i < cities; ++i)
	{
		newPopulation[index][i] = chromosone[i];
	}

}

int * TSP::rouletteSelection(double const * const fitness) const
{
	double sum = 0;
	for(size_t i = 0; i < chromosones; ++i)
	{
		sum += fitness[i];
	}

	double random = randomInclusive(sum);

	sum = 0;
	for(size_t i = 0; i < chromosones; ++i)
	{
		sum += fitness[i];
		if(sum >= random)
		{
			return solutions[i];
		}
	}
	assert(false && "A chromosone should have been picked by now");
	return(NULL);
}

void TSP::setRandomPath(int * chromosone)
{
	for(size_t i = 0; i < cities; ++i)
	{
		chromosone[i] = i;
	}

	for(size_t i = cities-1; i > 0; --i)
	{
		int random = (int)randomInclusive(i);
		int temp = chromosone[i];
		chromosone[i] = chromosone[random];
		chromosone[random] = temp;
	}
}

double TSP::evaluateFitness(int const * const chromosone) const
{
	return 1/totalDistance(chromosone);
}

double TSP::totalDistance(int const * const chromosone) const
{
	double distance = 0;
	for(size_t i = 0; i < cities-1; ++i)
	{
		double dx = citiesX[chromosone[i]] - citiesX[chromosone[i+1]];
		double dy = citiesY[chromosone[i]] - citiesY[chromosone[i+1]];

		distance += sqrt((pow(dx, 2.0) + pow(dy, 2.0)));
	}
	double dx = citiesX[chromosone[cities-1]] - citiesX[chromosone[0]];
	double dy = citiesY[chromosone[cities-1]] - citiesY[chromosone[0]];
	distance += sqrt((pow(dx, 2.0) + pow(dy, 2.0)));

	return distance;
}

double TSP::randomInclusive(double max)
{
	return ((double)rand() * max) / (double)RAND_MAX;
}

double TSP::randomExclusive(double max)
{
	return ((double)rand() * max) / ((double)RAND_MAX + 1);
}

int main(int argc, const char *argv[])
{
	TSP *tsp = new TSP(0.9, 0.02);
	size_t generations = 0, generationsWithoutImprovement = 0;
	double bestFitness = -1;
	double initialAverage = tsp->getAverageDistance();
	while(generations < 10000)
	{
		tsp->nextPopulation();
		++generations;
		double newFitness = tsp->getBestFitness();
		if(newFitness > bestFitness)
		{
			bestFitness = newFitness;
			generationsWithoutImprovement = 0;
		}
		else
		{
			++generationsWithoutImprovement;
		}
	}
	cout << "Number of generations: " << generations << endl;
	cout << "Best chromosone info: " << endl;
	cout << "\t-Path: " << tsp->getBestPathString() << endl;
	cout << "\t-Goal function: " << tsp->getBestFitness() << endl;
	cout << "\t-Distance: " << tsp->getLowestTotalDistance() << endl;
	cout << "Average distance: " << tsp->getAverageDistance() << endl;
	cout << "Initial average: " << initialAverage << endl;
	delete tsp;
	return 0;
}
