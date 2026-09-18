'use client';

import { Fragment } from 'react';
import { Listbox, Transition } from '@headlessui/react';
import { CheckIcon, ChevronUpDownIcon } from '@heroicons/react/20/solid';

export interface SelectorOption<T = string> {
  value: T;
  label: string;
  color?: string;
  bgColor?: string;
  borderColor?: string;
  icon?: string;
}

interface CustomSelectorProps<T = string> {
  value: T;
  onChange: (value: T) => void;
  options: SelectorOption<T>[];
  label?: string;
  isModified?: boolean;
  width?: string;
  placeholder?: string;
}

export default function CustomSelector<T = string>({
  value,
  onChange,
  options,
  label,
  isModified = false,
  width = 'w-32',
  placeholder = 'Select...'
}: CustomSelectorProps<T>) {
  const selected = options.find(opt => opt.value === value) || options[0];

  return (
    <div className="flex items-center gap-2">
      {label && (
        <span className="text-xs text-gray-600 font-medium">{label}:</span>
      )}
      <Listbox value={selected} onChange={(option) => onChange(option.value)}>
        <div className="relative">
          <Listbox.Button className={`
            relative ${width} cursor-pointer rounded-lg py-2 pl-4 pr-10 text-left
            focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500
            focus-visible:ring-offset-2 text-sm font-medium
            transition-all duration-150 hover:brightness-110 hover:scale-105
            ${selected?.bgColor || 'bg-gray-100'} ${selected?.color || 'text-gray-700'}
            ${isModified
              ? 'ring-2 ring-orange-400 ring-offset-2 shadow-md'
              : 'shadow-sm'
            }
          `}>
            <span className="block truncate">{selected?.label || placeholder}</span>
            <span className="pointer-events-none absolute inset-y-0 right-0 flex items-center pr-2">
              <ChevronUpDownIcon
                className="h-5 w-5 text-gray-500"
                aria-hidden="true"
              />
            </span>
          </Listbox.Button>
          <Transition
            as={Fragment}
            leave="transition ease-in duration-100"
            leaveFrom="opacity-100"
            leaveTo="opacity-0"
          >
            <Listbox.Options className="absolute z-50 mt-1 max-h-60 w-auto min-w-[9rem] overflow-auto rounded-lg bg-white py-1 text-sm shadow-xl ring-1 ring-black/5 focus:outline-none">
              {options.map((option) => (
                <Listbox.Option
                  key={String(option.value)}
                  className={({ active, selected }) =>
                    `relative cursor-pointer select-none py-2 pl-10 pr-4 transition-colors ${
                      active
                        ? `${option.bgColor || 'bg-gray-100'} ${option.color || 'text-gray-900'}`
                        : selected
                        ? `${option.bgColor || 'bg-gray-50'} ${option.color || 'text-gray-900'}`
                        : 'text-gray-700 hover:bg-gray-50'
                    }`
                  }
                  value={option}
                >
                  {({ selected }) => (
                    <>
                      <span className={`block truncate ${
                        selected ? 'font-medium' : 'font-normal'
                      }`}>
                        {option.label}
                      </span>
                      {selected ? (
                        <span className={`absolute inset-y-0 left-0 flex items-center pl-3 ${option.color || 'text-blue-600'}`}>
                          <CheckIcon className="h-4 w-4" aria-hidden="true" />
                        </span>
                      ) : null}
                    </>
                  )}
                </Listbox.Option>
              ))}
            </Listbox.Options>
          </Transition>
        </div>
      </Listbox>

      {isModified && (
        <span className="inline-flex items-center gap-1 text-xs text-orange-600 font-medium animate-pulse">
          <span className="w-1.5 h-1.5 bg-orange-500 rounded-full"></span>
          Modified
        </span>
      )}
    </div>
  );
}

// Export quality options for convenience
export const qualityOptions: SelectorOption<string>[] = [
  {
    value: 'smooth',
    label: 'Smooth',
    color: 'text-green-700',
    bgColor: 'bg-green-100'
  },
  {
    value: 'corrected',
    label: 'Corrected',
    color: 'text-yellow-700',
    bgColor: 'bg-yellow-100'
  },
  {
    value: 'fail',
    label: 'Failed',
    color: 'text-red-700',
    bgColor: 'bg-red-100'
  },
  {
    value: 'abort',
    label: 'Aborted',
    color: 'text-purple-700',
    bgColor: 'bg-purple-100'
  },
  {
    value: 'N/A',
    label: 'Unlabelled',
    color: 'text-gray-700',
    bgColor: 'bg-gray-100'
  },
];
